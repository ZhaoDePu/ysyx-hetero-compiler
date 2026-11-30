#define _POSIX_C_SOURCE 200809L
#include "c11_qwen_bpe.h"
#include "c17_simd.h"
#include "c18c_profile.h"
#include "z15_dualhp.h"
#include "z15_exec_option.h"
#include "c12_qwen_ref.h"
#ifdef YSYX_C11B_NATIVE
#include "hal_reference_c6.h"
#include "c11b_qwen_z15_cmdq.h"
#endif

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_IDS = 2048, MAX_PROMPT = 4096, IM_END = 151645, END_OF_TEXT = 151643 };
static const char system_role[] =
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>";
static const char *const bench_prompts[] = {
    "请用两段通俗的中文解释什么是 FPGA、它和 CPU 的区别，并给出一个实际用途。",
    "Explain what a systolic array is in two complete sentences. Include how data moves and why it is efficient for matrix multiplication.",
    "用 Python 写一个计算第 n 个斐波那契数的迭代函数。请给出完整代码和一句中文解释。",
};

typedef struct {
    const char *weights, *tokenizer, *mode, *backend, *csv, *plain, *chat, *prompt;
    const char *logits_path;
    unsigned steps, min_steps, kv_bits;
    int turbo, trace_steps;
#ifdef YSYX_C11B_NATIVE
    const char *golden, *fallback_weights;
    valence_target target;
    unsigned token;
    int token_given, auto_target, mmio_profile_given;
#endif
} options;

typedef struct {
    qwen_reference *model;
    qwen_bpe *bpe;
    FILE *logits_dump;
    unsigned position;
    unsigned turn, records;
#ifdef YSYX_C11B_NATIVE
    ysyx_hal_t hal;
    c11b_z15 *device;
#endif
} session;

static double clock_seconds(clockid_t clock)
{
    struct timespec now;
    if (clock_gettime(clock, &now))
        return 0;
    return (double)now.tv_sec + now.tv_nsec / 1000000000.0;
}

static double seconds(void)
{
    return clock_seconds(CLOCK_MONOTONIC);
}

static int chat_prompt(const qwen_bpe *bpe, const char *prompt, int first, uint32_t *ids)
{
    char text[MAX_PROMPT + 256];
    int length = snprintf(text, sizeof(text), "%s\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                          first ? system_role : "", prompt);
    if (length < 0 || (size_t)length >= sizeof(text))
        return -1;
    return qwen_bpe_encode(bpe, text, ids, MAX_IDS);
}

static unsigned best(const int32_t *logits, int suppress_stop)
{
#if C17_NEON
    if (!suppress_stop) {
        int32x4_t maximum = vdupq_n_s32(INT32_MIN);
        for (unsigned i = 0; i < QWEN_VOCAB; i += 4)
            maximum = vmaxq_s32(maximum, vld1q_s32(logits + i));
        const int32_t score = vmaxvq_s32(maximum);
        for (unsigned i = 0; i < QWEN_VOCAB; ++i)
            if (logits[i] == score)
                return i;
    }
#endif
    unsigned id = 0;
    for (unsigned i = 1; i < QWEN_VOCAB; ++i)
        if ((!suppress_stop || (i != IM_END && i != END_OF_TEXT)) && logits[i] > logits[id])
            id = i;
    return id;
}

static int dump_logits(FILE *file, const int32_t *logits)
{
    if (!file)
        return 0;
    uint8_t block[4096];
    for (unsigned first = 0; first < QWEN_VOCAB; first += sizeof(block) / 4) {
        unsigned count = QWEN_VOCAB - first;
        if (count > sizeof(block) / 4)
            count = sizeof(block) / 4;
        for (unsigned j = 0; j < count; ++j) {
            const uint32_t value = (uint32_t)logits[first + j];
            for (unsigned i = 0; i < 4; ++i)
                block[j * 4 + i] = (uint8_t)(value >> (8 * i));
        }
        if (fwrite(block, 4, count, file) != count)
            return -1;
    }
    return 0;
}

static const int32_t *step(session *chat, unsigned id)
{
    const int32_t *result = qwen_reference_step(chat->model, id);
    if (!result || dump_logits(chat->logits_dump, result))
        return NULL;
    ++chat->position;
    return result;
}

static int advance(session *chat, unsigned id)
{
#ifdef YSYX_C11B_NATIVE
    if (qwen_reference_advance(chat->model, id))
        return -1;
    ++chat->position;
    return 0;
#else
    return step(chat, id) ? 0 : -1;
#endif
}

static void reset(session *chat)
{
    chat->position = 0;
    chat->turn = 0;
    qwen_reference_reset(chat->model);
}

static int turn(session *chat, const char *prompt, const options *o, FILE *csv)
{
    const unsigned limit = o->steps;
    uint32_t ids[MAX_IDS];
    int count = chat_prompt(chat->bpe, prompt, !chat->turn, ids);
    if (count <= 0 || chat->position + (unsigned)count + limit + 1u >
        qwen_reference_context(chat->model)) {
        fputs("Invalid UTF-8 or prompt and decode budget exceed context; use /reset.\n", stderr);
        return 1;
    }
    const int32_t *logits = NULL;
#ifdef YSYX_C11B_NATIVE
    ysyx_stats_t before;
    z15_hp1_stats hp1_before, hp1_after;
    if (o->trace_steps && z15_dualhp_stats(&chat->hal, &hp1_before))
        return -1;
    uint64_t vpu_before = 0;
    if (chat->device) {
        if (c11b_z15_stats(chat->device, &before))
            return -1;
        vpu_before = c11b_z15_vpu_ticks(chat->device);
    }
#endif
    const double start = seconds();
#ifdef YSYX_C11B_NATIVE
    logits = c16_qwen_prefill(chat->model, ids, (unsigned)count);
    if (!logits || dump_logits(chat->logits_dump, logits))
        return -1;
    chat->position += (unsigned)count;
#else
    for (int i = 0; i + 1 < count; ++i)
        if (advance(chat, ids[i]))
            return -1;
    logits = step(chat, ids[count - 1]);
    if (!logits)
        return -1;
#endif
    const double prefill = seconds() - start;
#ifdef YSYX_C11B_NATIVE
    if (o->trace_steps) {
        if (z15_dualhp_stats(&chat->hal, &hp1_after))
            return -1;
        if (hp1_after.mode)
            z15_dualhp_report(stderr, "prefill", &hp1_before, &hp1_after);
    }
#endif

    const double begin = seconds();
    const int profile = o->trace_steps && c18c_profile_enabled();
    const int epilogue_trace = o->trace_steps && !strcmp(o->backend, "p21a-reference");
    unsigned generated = 0;
    for (; generated < limit; ++generated) {
        unsigned id;
        const int suppress_stop = generated < o->min_steps;
        if (!c20_qwen_select(chat->model, suppress_stop, &id))
            id = best(logits, suppress_stop);
        if (id == IM_END || id == END_OF_TEXT)
            break;
        size_t bytes = 0;
        const char *piece = qwen_bpe_piece(chat->bpe, id, &bytes);
        if (!piece || fwrite(piece, 1, bytes, stdout) != bytes || fflush(stdout))
            return -1;
        const c18c_qwen_profile cpu_before = profile ? c12_qwen_cpu_profile(chat->model) : (c18c_qwen_profile){0};
        const double step_start = o->trace_steps ? seconds() : 0;
        const double cpu_start = o->trace_steps ? clock_seconds(CLOCK_THREAD_CPUTIME_ID) : 0;
#ifdef YSYX_C11B_NATIVE
        ysyx_stats_t token_before;
        const z15_cmdq_stats queue_before = c11b_z15_queue_stats(chat->device);
        const valence_submission_stats submit_before = c11b_z15_submission_stats(chat->device);
        if (o->trace_steps && chat->device && c11b_z15_stats(chat->device, &token_before))
            return -1;
#endif
        const c21_qwen_io epilogue_before = epilogue_trace ? c21_qwen_transfers(chat->model) :
                                                                (c21_qwen_io){0};
        if (generated + 1 == limit) {
            if (advance(chat, id))
                return -1;
        } else if (!(logits = step(chat, id))) {
            return -1;
        }
        if (o->trace_steps) {
            double latency = seconds() - step_start;
            fprintf(stderr, "decode_step=%u token=%u ms=%.6f tok/s=%.3f host_cpu_ms=%.6f",
                    generated + 1, id, latency * 1000, latency > 0 ? 1 / latency : 0,
                    (clock_seconds(CLOCK_THREAD_CPUTIME_ID) - cpu_start) * 1000);
#ifdef YSYX_C11B_NATIVE
            if (chat->device) {
                ysyx_stats_t token_after;
                if (c11b_z15_stats(chat->device, &token_after))
                    return -1;
                fprintf(stderr, " wall=%" PRIu64 " npu_vpu=%" PRIu64 " gpu=%" PRIu64
                        " dma_bytes=%" PRIu64 " overlap=%" PRIu64,
                        token_after.wall_ticks - token_before.wall_ticks,
                        token_after.npu_ticks - token_before.npu_ticks,
                        token_after.gpu_ticks - token_before.gpu_ticks,
                        token_after.dma_bytes - token_before.dma_bytes,
                        token_after.npu_gpu_overlap_ticks - token_before.npu_gpu_overlap_ticks);
                const z15_cmdq_stats queue_after = c11b_z15_queue_stats(chat->device);
                fprintf(stderr, " decode_upload_bytes=%" PRIu64 " cmdq_commands=%" PRIu64
                        " cmdq_cycles=%" PRIu64,
                        queue_after.upload_bytes - queue_before.upload_bytes,
                        queue_after.commands - queue_before.commands,
                        queue_after.cycles - queue_before.cycles);
                const valence_submission_stats submit_after = c11b_z15_submission_stats(chat->device);
                fprintf(stderr, " batches=%" PRIu64 " descriptor_words=%" PRIu64
                        " mmio_writes=%" PRIu64 " doorbells=%" PRIu64 " host_writes=%" PRIu64
                        " host_reads=%" PRIu64,
                        submit_after.batches - submit_before.batches,
                        submit_after.descriptor_words - submit_before.descriptor_words,
                        submit_after.mmio_writes - submit_before.mmio_writes,
                        submit_after.doorbells - submit_before.doorbells,
                        submit_after.host_writes - submit_before.host_writes,
                        submit_after.host_reads - submit_before.host_reads);
                static const char *const names[VALENCE_READ_KINDS] = {
                    "qkv", "o_proj", "gate_up", "down_proj", "lm_head", "other"
                };
                uint64_t read_bytes = 0;
                for (unsigned i = 0; i < VALENCE_READ_KINDS; ++i) {
                    const uint64_t bytes = submit_after.read_bytes[i] - submit_before.read_bytes[i];
                    const uint64_t calls = submit_after.read_calls[i] - submit_before.read_calls[i];
                    read_bytes += bytes;
                    fprintf(stderr, " read_%s_bytes=%" PRIu64 " read_%s_calls=%" PRIu64,
                            names[i], bytes, names[i], calls);
                }
                fprintf(stderr, " host_read_bytes=%" PRIu64, read_bytes);
                if (z15_dualhp_stats(&chat->hal, &hp1_before))
                    return -1;
                if (hp1_before.mode) {
                    const uint32_t rd = hp1_before.reads - hp1_after.reads;
                    const uint32_t wr = hp1_before.writes - hp1_after.writes;
                    fprintf(stderr, " dual_hp_mode=%" PRIu32 " hp1_read_beats=%" PRIu32
                                    " hp1_write_beats=%" PRIu32 " hp1_errors=%" PRIu32
                                    " hp1_bytes=%" PRIu64,
                            hp1_before.mode, rd, wr, hp1_before.errors, ((uint64_t)rd + wr) * 32u);
                    hp1_after = hp1_before;
                }
            }
#endif
            if (profile) {
                const c18c_qwen_profile cpu_after = c12_qwen_cpu_profile(chat->model);
                fprintf(stderr, " arm_raw_ms=%.3f arm_block16_ms=%.3f arm_norm_quant_ms=%.3f"
                        " arm_attention_ms=%.3f arm_swiglu_ms=%.3f",
                        (cpu_after.raw_ns - cpu_before.raw_ns) / 1e6,
                        (cpu_after.block16_ns - cpu_before.block16_ns) / 1e6,
                        (cpu_after.norm_quant_ns - cpu_before.norm_quant_ns) / 1e6,
                        (cpu_after.attention_ns - cpu_before.attention_ns) / 1e6,
                        (cpu_after.swiglu_ns - cpu_before.swiglu_ns) / 1e6);
#ifdef YSYX_C11B_NATIVE
                const valence_submission_stats io = c11b_z15_submission_stats(chat->device);
                fprintf(stderr, " host_ddr_read_ms=%.3f host_ddr_write_ms=%.3f"
                        " host_cache_sync_ms=%.3f host_cmdq_ms=%.3f",
                        (io.ddr_read_ns - submit_before.ddr_read_ns) / 1e6,
                        (io.ddr_write_ns - submit_before.ddr_write_ns) / 1e6,
                        (io.cache_sync_ns - submit_before.cache_sync_ns) / 1e6,
                        (io.cmdq_ns - submit_before.cmdq_ns) / 1e6);
#endif
            }
            if (epilogue_trace) {
                const c21_qwen_io epilogue = c21_qwen_transfers(chat->model);
                fprintf(stderr, " p21a_partial_bytes=%" PRIu64 " p21a_d2h_bytes=%" PRIu64
                        " p21a_debug_d2h_bytes=%" PRIu64,
                        epilogue.partial_bytes - epilogue_before.partial_bytes,
                        epilogue.host_bytes - epilogue_before.host_bytes,
                        epilogue.diagnostic_bytes - epilogue_before.diagnostic_bytes);
            }
            fputc('\n', stderr);
        }
    }
    const double elapsed = seconds() - begin;
    if (advance(chat, IM_END))
        return -1;
    const double rate = elapsed > 0 ? generated / elapsed : 0;
    if (putchar('\n') == EOF)
        return -1;
    ++chat->turn;
    ++chat->records;
    const char *backend = "software_reference";
#ifdef YSYX_C11B_NATIVE
    if (chat->device || !strcmp(o->backend, "p21a-reference"))
        backend = o->backend;
#endif
    fprintf(stderr, "prefill %.3f ms, decode %.3f tok/s (%u tokens, %s)\n",
            prefill * 1000, rate, generated, backend);
    if (csv && fprintf(csv, "%u,%d,%u,%.6f,%.6f,%.6f,%s",
                       chat->records, count, generated, prefill * 1000, elapsed * 1000, rate, backend) < 0)
        return -1;
#ifdef YSYX_C11B_NATIVE
    if (chat->device) {
        ysyx_stats_t after;
        if (c11b_z15_stats(chat->device, &after))
            return -1;
        const uint64_t vpu = c11b_z15_vpu_ticks(chat->device) - vpu_before;
        const uint64_t npu = after.npu_ticks - before.npu_ticks - vpu;
        const uint64_t gpu = after.gpu_ticks - before.gpu_ticks;
        const uint64_t wall = after.wall_ticks - before.wall_ticks;
        const uint64_t dma = after.dma_bytes - before.dma_bytes;
        const uint64_t peak = c11b_z15_peak_bytes(chat->device);
        fprintf(stderr, "%s wall=%" PRIu64 " npu_attn=%" PRIu64 " vpu=%" PRIu64
                " gpu=%" PRIu64 " dma_bytes=%" PRIu64 " ddr_high_water=%" PRIu64 " ERROR=%" PRIu32 "\n",
                backend, wall, npu, vpu, gpu, dma, peak, after.abi_error);
        if (csv && fprintf(csv, ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                           ",%" PRIu64 ",%" PRIu64 ",%" PRIu32,
                           wall, npu, vpu, gpu, dma, peak, after.abi_error) < 0)
            return -1;
    } else if (csv && fputs(",,,,,,,", csv) == EOF) {
        return -1;
    }
#endif
    return csv && (fputc('\n', csv) == EOF || fflush(csv)) ? -1 : 0;
}

static int parse(options *o, int argc, char **argv)
{
#ifdef YSYX_C11B_NATIVE
    *o = (options){.mode = "chat", .backend = "cpu", .steps = 48};
#else
    *o = (options){.mode = "chat", .backend = "sim", .steps = 48};
#endif
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (++i == argc)
            return -1;
        const char *value = argv[i];
        if (!strcmp(key, "--weights")) o->weights = value;
        else if (!strcmp(key, "--tokenizer")) o->tokenizer = value;
        else if (!strcmp(key, "--mode")) o->mode = value;
        else if (!strcmp(key, "--backend")) o->backend = value;
        else if (!strcmp(key, "--csv")) o->csv = value;
        else if (!strcmp(key, "--dump-logits")) o->logits_path = value;
        else if (!strcmp(key, "--prompt")) o->prompt = value;
        else if (!strcmp(key, "--encode")) o->plain = value;
        else if (!strcmp(key, "--encode-chat")) o->chat = value;
#ifdef YSYX_C11B_NATIVE
        else if (!strcmp(key, "--target")) {
            if (strcmp(value, "step2") && strcmp(value, "p17") && strcmp(value, "auto"))
                return -1;
            o->auto_target = !strcmp(value, "auto");
            o->target = !strcmp(value, "p17") ? VALENCE_P17 : VALENCE_STEP2;
        }
        else if (!strcmp(key, "--fallback-weights")) o->fallback_weights = value;
        else if (!strcmp(key, "--mmio-profile")) {
            if (strcmp(value, "v1") && strcmp(value, "turbo"))
                return -1;
            o->mmio_profile_given = 1;
            o->turbo = !strcmp(value, "turbo");
        }
        else if (!strcmp(key, "--kv-bits")) {
            if ((value[0] != '4' && value[0] != '8') || value[1])
                return -1;
            o->kv_bits = (unsigned)(value[0] - '0');
        }
        else if (!strcmp(key, "--golden")) o->golden = value;
        else if (!strcmp(key, "--token-id")) {
            char *end;
            errno = 0;
            unsigned long n = strtoul(value, &end, 10);
            if (!*value || errno || *end || n >= QWEN_VOCAB)
                return -1;
            o->token = (unsigned)n;
            o->token_given = 1;
        }
#endif
        else if (!strcmp(key, "--trace-steps")) {
            if (strcmp(value, "on") && strcmp(value, "off"))
                return -1;
            o->trace_steps = !strcmp(value, "on");
        }
        else if (!strcmp(key, "--max-new-tokens") || !strcmp(key, "--min-new-tokens")) {
            char *end;
            errno = 0;
            unsigned long n = strtoul(value, &end, 10);
            if (errno || *end || !n || n > 512)
                return -1;
            if (!strcmp(key, "--min-new-tokens"))
                o->min_steps = (unsigned)n;
            else
                o->steps = (unsigned)n;
        } else {
            return -1;
        }
    }
    const int encode = !!o->plain + !!o->chat;
    return o->min_steps > o->steps || !o->tokenizer || encode > 1 || (!encode && !o->weights) ||
           (o->prompt && (encode || strcmp(o->mode, "chat"))) ||
#ifdef YSYX_C11B_NATIVE
           (strcmp(o->backend, "cpu") && strcmp(o->backend, "z15") &&
            strcmp(o->backend, "cmdq-reference") && strcmp(o->backend, "p21a-reference")) ||
           (!strcmp(o->backend, "p21a-reference") &&
            (o->target != VALENCE_P17 || encode || !strcmp(o->mode, "verify"))) ||
           (!strcmp(o->backend, "cmdq-reference") && (o->target != VALENCE_P17 || encode)) ||
           (encode && !strcmp(o->backend, "z15")) ||
           (o->auto_target && (strcmp(o->backend, "z15") || o->mmio_profile_given)) ||
           (o->fallback_weights && !o->auto_target) ||
           (o->turbo && strcmp(o->backend, "z15")) ||
           (o->target == VALENCE_P17 && (o->turbo || !strcmp(o->backend, "cpu"))) ||
           (!strcmp(o->mode, "verify") ? !o->golden || !o->token_given || encode || o->csv
             : (strcmp(o->mode, "chat") && strcmp(o->mode, "bench")) || o->golden || o->token_given);
#else
           (strcmp(o->mode, "chat") && strcmp(o->mode, "bench")) ||
           (strcmp(o->backend, "sim") && strcmp(o->backend, "hw"));
#endif
}

static int run_console(session *chat, const options *o, FILE *csv)
{
    if (!strcmp(o->mode, "bench")) {
        for (unsigned i = 0; i < sizeof(bench_prompts) / sizeof(bench_prompts[0]); ++i) {
            reset(chat);
            printf("[%u] %s\n", i + 1, bench_prompts[i]);
            if (turn(chat, bench_prompts[i], o, csv))
                return -1;
        }
        return 0;
    }
    if (o->prompt)
        return turn(chat, o->prompt, o, csv);
    char line[MAX_PROMPT];
    for (;;) {
        if (fputs("user> ", stdout) == EOF || fflush(stdout))
            return -1;
        if (!fgets(line, sizeof(line), stdin))
            return ferror(stdin) ? -1 : 0;
        size_t bytes = strlen(line);
        if (bytes == sizeof(line) - 1 && line[bytes - 1] != '\n') {
            int c;
            do {
                c = getchar();
            } while (c != '\n' && c != EOF);
            fputs("Input line is too long.\n", stderr);
            continue;
        }
        line[strcspn(line, "\r\n")] = '\0';
        if (!strcmp(line, "/quit"))
            return 0;
        if (!strcmp(line, "/reset")) {
            reset(chat);
            continue;
        }
        if (*line && turn(chat, line, o, csv) < 0)
            return -1;
    }
}

#ifdef YSYX_C11B_NATIVE
static int verify_token(session *chat, const options *o)
{
    FILE *f = fopen(o->golden, "rb");
    if (!f)
        return 1;
    const int32_t *got = step(chat, o->token);
    int32_t diff = -1;
    if (got) {
        for (unsigned i = 0; i < QWEN_VOCAB; ++i) {
            uint8_t lane[4];
            if (fread(lane, 1, 4, f) != 4) {
                diff = (int32_t)i;
                break;
            }
            uint32_t gold = (uint32_t)lane[0] | (uint32_t)lane[1] << 8 |
                            (uint32_t)lane[2] << 16 | (uint32_t)lane[3] << 24;
            if ((uint32_t)got[i] != gold) {
                diff = (int32_t)i;
                break;
            }
        }
    }
    const int valid = got && diff < 0 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!valid) {
        fprintf(stderr, "Golden verification failed (first mismatching logit %" PRId32 ").\n", diff);
        return 1;
    }
    if (chat->device) {
        ysyx_stats_t s;
        if (c11b_z15_stats(chat->device, &s))
            return 1;
        printf("z15 wall=%" PRIu64 " ddr_peak=%" PRIu64 " ERROR=%" PRIu32
               " invalid_dma=%" PRIu32 "\n", s.wall_ticks,
               c11b_z15_peak_bytes(chat->device), s.abi_error, s.invalid_dma_descriptors);
    }
    printf("%s_VERIFY_PASS token=%u logits_bytes=%zu backend=%s\n",
           c12_qwen_mixed(chat->model) ? "C12" : "C11B", o->token, QWEN_VOCAB * sizeof(*got), o->backend);
    return 0;
}
#endif

#ifdef YSYX_C11B_NATIVE
static int native_start(session *chat, const options *o)
{
    valence_target target = o->target;
    int turbo = o->turbo;
    const char *weights = o->weights;
    const char *why = NULL;
    const int cpu = !strcmp(o->backend, "cpu");
    const int p21a = !strcmp(o->backend, "p21a-reference");
    if (!strcmp(o->backend, "cmdq-reference")) {
        const char *mode = getenv("YSYX_EXEC_MODE");
        if ((mode && !strcmp(mode, "mmio")) || ysyx_hal_reference_cmdq_open(&chat->hal, &why))
            return -1;
    } else if (!cpu && !p21a) {
        FILE *state = fopen("/sys/class/fpga_manager/fpga0/state", "r");
        char line[32];
        const int operating = state && fgets(line, sizeof(line), state) &&
                              (!strcmp(line, "operating\n") || !strcmp(line, "operating"));
        if (state)
            fclose(state);
        if (!operating) {
            fputs("Z15 FPGA Manager must be operating before UIO open.\n", stderr);
            return -1;
        }
        if (ysyx_hal_linux_open(&chat->hal, NULL, NULL, &why)) {
            fprintf(stderr, "%s\n", why ? why : "could not open Z15 UIO");
            return -1;
        }
    }
    if (o->auto_target) {
        if (c16_z15_detect(&chat->hal, &target, &turbo)) {
            fputs("Unsupported Z15 extension or missing Phase 18 CMDQ capability.\n", stderr);
            return -1;
        }
        if (target == VALENCE_STEP2 && o->fallback_weights)
            weights = o->fallback_weights;
        fprintf(stderr, "Z15 auto target: %s, weights=%s\n",
                target == VALENCE_P17 ? "Phase 18" : turbo ? "Step 2-v3 Turbo" : "Step 2 v1",
                weights);
    }
    chat->model = qwen_reference_open(weights);
    if (!chat->model) {
        fprintf(stderr, "Cannot open Qwen weights: %s\n", weights);
        return -1;
    }
    const int mixed = c12_qwen_mixed(chat->model);
    if (o->kv_bits && c12_qwen_cache_bits(chat->model, o->kv_bits))
        return -1;
    if (p21a) {
        if (!c21_qwen_enable(chat->model, !!o->logits_path))
            return 0;
        fputs("P21A reference requires S3-H2 G64 weights with the KV8 cache.\n", stderr);
        return -1;
    }
    if (cpu)
        return mixed ? 0 : qwen_reference_native(chat->model, NULL);
    if (!mixed && !strcmp(o->backend, "cmdq-reference"))
        return -1;
    if (target == VALENCE_STEP2 && c14_qwen_block16(chat->model)) {
        fputs("Step 2 requires C12 KV8 weights; supply --fallback-weights with --target auto.\n", stderr);
        return -1;
    }
    size_t bytes;
    const uint8_t *data = qwen_reference_image(chat->model, &bytes);
    chat->device = c11b_z15_open_target(&chat->hal, data, bytes, target, &why);
    if (!chat->device) {
        fprintf(stderr, "%s\n", why ? why : "could not open the Z15 Qwen runtime");
        return -1;
    }
    if (turbo && c12_z15_enable_turbo(chat->device)) {
        fputs("The selected Turbo image did not report MMIO extension 0x0c0c0101.\n", stderr);
        return -1;
    }
    if (mixed) {
        fputs(target == VALENCE_P17
              ? "Valence P17: packed W4/INT8 TC projections and Q16 nonlinearities.\n"
              : "Valence C12: NPU projections, GPU RoPE/residual and host Q16 nonlinearities.\n", stderr);
        c12_z15_p22_chat(chat->device, !o->logits_path && strcmp(o->mode, "verify"));
        return c12_z15_attach(chat->model, chat->device, (UINT32_C(1) << (QWEN_LAYERS + 1)) - 1);
    }
    return qwen_reference_native(chat->model, c11b_z15_ops(chat->device));
}
#endif

int main(int argc, char **argv)
{
    if (z15_exec_option(&argc, argv))
        return 2;
    static const char help[] =
#ifdef YSYX_C11B_NATIVE
         "z15_qwen25_chat --weights FILE --tokenizer FILE [--backend cpu|z15|cmdq-reference|p21a-reference] "
        "[--kv-bits 4|8 (C12 default: 8)] [--target step2|p17|auto] [--fallback-weights FILE] [--exec-mode auto|p18b|p19a|p20a-tma|p20a-coalesced|cmdq|mmio] [--dual-hp off|auto|on|stripe4k] [--exec-stats] [--mmio-profile v1|turbo] [--mode verify --token-id ID --golden FILE]\n"
        "Chat and bench options: "
#else
        "ysyx_qwen_chat --weights FILE --tokenizer FILE [--backend sim] "
#endif
        "[--mode chat|bench] [--prompt TEXT] [--max-new-tokens N] [--min-new-tokens N] [--gpu-offload auto|on|off] [--p21a-epilogue auto|on|off] [--trace-steps on|off] [--csv FILE] [--dump-logits FILE]\n"
        "--tokenizer FILE --encode TEXT|--encode-chat PROMPT\n";
    options o;
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        fputs(help, stdout);
        return 0;
    }
    if (parse(&o, argc, argv)) {
        fputs(help, stderr);
        return 2;
    }
#ifndef YSYX_C11B_NATIVE
    if (!strcmp(o.backend, "hw")) {
        fputs("Full-model Z15 hardware execution has not been signed off. Use --backend sim.\n", stderr);
        return 2;
    }
#endif
    session chat = {0};
    chat.bpe = qwen_bpe_open(o.tokenizer);
    if (!chat.bpe) {
        fputs("Invalid Qwen tokenizer asset.\n", stderr);
        return 1;
    }
    int rc = 0;
    if (o.chat || o.plain) {
        uint32_t ids[MAX_IDS];
        int count = o.chat ? chat_prompt(chat.bpe, o.chat, 1, ids) :
                            qwen_bpe_encode(chat.bpe, o.plain, ids, MAX_IDS);
        if (count < 0)
            rc = 1;
        for (int i = 0; i < count; ++i)
            printf("%u\n", ids[i]);
    } else {
#ifndef YSYX_C11B_NATIVE
        chat.model = qwen_reference_open(o.weights);
#endif
        FILE *csv = o.csv ? fopen(o.csv, "w") : NULL;
        chat.logits_dump = o.logits_path ? fopen(o.logits_path, "wb") : NULL;
        if ((o.csv && !csv) || (o.logits_path && !chat.logits_dump)
#ifndef YSYX_C11B_NATIVE
            || !chat.model
#endif
        ) {
            fputs("Cannot open Qwen input or output files.\n", stderr);
            rc = 1;
#ifdef YSYX_C11B_NATIVE
        } else if (native_start(&chat, &o)) {
            rc = 1;
        } else if (!strcmp(o.mode, "verify")) {
            rc = verify_token(&chat, &o);
#endif
        } else {
            if (csv) {
                fputs("turn,prefill_tokens,decode_tokens,prefill_ms,decode_ms,tokens_per_second,backend", csv);
#ifdef YSYX_C11B_NATIVE
                fputs(",wall_ticks,npu_attn_ticks,vpu_ticks,gpu_ticks,dma_bytes,ddr_high_water,abi_error", csv);
#endif
                fputc('\n', csv);
            }
            rc = run_console(&chat, &o, csv) != 0;
        }
        if (csv && fclose(csv))
            rc = 1;
        if (chat.logits_dump && fclose(chat.logits_dump))
            rc = 1;
    }
#ifdef YSYX_C11B_NATIVE
    c11b_z15_close(chat.device);
    if (chat.hal.close) {
        if (z15_dualhp_finish(&chat.hal))
            rc = 1;
        chat.hal.close(chat.hal.ctx);
    }
#endif
    qwen_reference_close(chat.model);
    qwen_bpe_close(chat.bpe);
    return rc;
}
