CC ?= gcc
AR ?= ar
OUT ?= /dev/shm/ysyx_compiler_c5/runtime/linux
CPPFLAGS ?=
CFLAGS ?= -O2
WARNFLAGS := -std=c99 -Wall -Wextra -Werror
LDFLAGS ?=
LDLIBS ?=

.PHONY: all check
all: $(OUT)/ysyx_run $(OUT)/ysyx_yolo26n_cli $(OUT)/libysyx_yolo26n.a

$(OUT):
	mkdir -p "$@"

$(OUT)/%.o: %.c ysyx_rt.h z15_regs.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -c "$<" -o "$@"

$(OUT)/libysyx_rt.a: $(OUT)/ysyx_rt.o $(OUT)/z15_cmdq.o
	$(AR) rcs "$@" $^

$(OUT)/ysyx_run: $(OUT)/ysyx_run.o $(OUT)/hal_linux_uio.o $(OUT)/z15_dualhp.o $(OUT)/libysyx_rt.a
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

$(OUT)/test-z15-abi: tests/z15_abi.c $(OUT)/libysyx_rt.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $^ $(LDLIBS) -o "$@"

check: $(OUT)/test-z15-abi
	env -u YSYX_C8_GPU_UPLOAD "$<" ../deploy/z15_board_kit/cases/00-mixed/program.yhb ../deploy/z15_board_kit/cases/51-vpu-attention/program.yhb 1752
	YSYX_C8_GPU_UPLOAD=always "$<" ../deploy/z15_board_kit/cases/00-mixed/program.yhb ../deploy/z15_board_kit/cases/51-vpu-attention/program.yhb 3504

$(OUT)/yolo26n_post.o $(OUT)/ysyx_yolo26n_api.o $(OUT)/ysyx_yolo26n_cli.o: yolo26n_post.h ../include/ysyx_yolo26n_api.h
$(OUT)/hal_reference_c6.o $(OUT)/ysyx_yolo26n_api.o: hal_reference_c6.h
$(OUT)/ysyx_yolo26n_api.o $(OUT)/ysyx_yolo26n_cli.o: yolo26n_target.h
$(OUT)/yolo26n_post.o: CFLAGS += -ffp-contract=off

$(OUT)/libysyx_yolo26n.a: $(addprefix $(OUT)/,ysyx_yolo26n_api.o yolo26n_post.o ysyx_rt.o z15_cmdq.o hal_linux_uio.o z15_dualhp.o hal_reference_c6.o)
	$(AR) rcs "$@" $^

$(OUT)/ysyx_yolo26n_cli: $(OUT)/ysyx_yolo26n_cli.o $(OUT)/libysyx_yolo26n.a
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

$(OUT)/ysyx_rt.o: c10_session_core.h
$(OUT)/ysyx_yolo26n_api.o: c10_session.h c10_session_core.h

.PHONY: c10-session-check
c10-session-check: $(OUT)/test-c10-session
	"$<" ../deploy/z15_board_kit/cases/00-mixed/program.yhb

$(OUT)/test-c10-session: tests/c10_session.c $(OUT)/libysyx_rt.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $^ $(LDLIBS) -o "$@"

.PHONY: c10
c10: $(OUT)/z15_yolo_live_c10

$(OUT)/c10_service.o: c10_session.h c10_session_core.h c10_pixels.h c10_v4l2.h yolo26n_target.h
$(OUT)/c10_v4l2.o: c10_v4l2.h c10_pixels.h
$(OUT)/c10_pixels.o: c10_pixels.h c10_jpeg.h
$(OUT)/c10_jpeg.o: c10_jpeg.h c10_jpeg_tables.h

$(OUT)/z15_yolo_live_c10: $(addprefix $(OUT)/,c10_service.o c10_pixels.o c10_v4l2.o c10_jpeg.o libysyx_yolo26n.a)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -lm -o "$@"

c10: $(OUT)/z15_c10_benchmark

$(OUT)/c10_benchmark.o: c10_session.h c10_session_core.h hal_reference_c6.h

$(OUT)/z15_c10_benchmark: $(addprefix $(OUT)/,c10_benchmark.o ysyx_rt.o z15_cmdq.o hal_linux_uio.o z15_dualhp.o hal_reference_c6.o)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -lm -o "$@"

.PHONY: c11-qwen
c11-qwen: $(OUT)/ysyx_qwen_chat

$(OUT)/c11_qwen_ref.o $(OUT)/c11_qwen_chat.o: c11_qwen_ref.h
$(OUT)/c11_qwen_ref.o: c12_qwen_ref.h c12_qwen_cache.h c21_qwen_p21a.inc p21a_epilogue.h
$(OUT)/c11_qwen_bpe.o $(OUT)/c11_qwen_chat.o: c11_qwen_bpe.h
$(OUT)/c11_qwen_chat.o: z15_exec_option.h

$(OUT)/ysyx_qwen_chat: $(addprefix $(OUT)/,c11_qwen_chat.o c11_qwen_bpe.o c11_qwen_ref.o)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

.PHONY: c11b-qwen
c11b-qwen: $(OUT)/z15_qwen25_chat

# Host-only Phase 23 software reference. Built separately from the board CLI.
.PHONY: c23-qwen15b-reference
c23-qwen15b-reference: $(OUT)/c23_qwen15b.so

$(OUT)/c23_qwen15b.so: c23_qwen15b.c qwen_group_dot.h p21a_epilogue.h p22_contract/p22_vc.c p22_contract/p22_vc.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -shared -fPIC c23_qwen15b.c p22_contract/p22_vc.c $(LDFLAGS) $(LDLIBS) -o "$@"

$(OUT)/c11b_rope_words.h: ../tools/c11b_emit_rope.py ../hetero_compiler/c11_qwen_rope.py | $(OUT)
	cd .. && python3 -B -m tools.c11b_emit_rope > "$@.tmp"
	mv -f -- "$@.tmp" "$@"

$(OUT)/c11b_qwen_z15.o: c11b_qwen_z15.c c20_qwen_g11b.inc c21_p21a_z15.inc c21b_p21a_pipeline.inc c22_p22b_attention.inc c22_fused.inc gpu/c20_g11b_layout.h gpu/c20_g11b_words.h c11b_qwen_z15_cmdq.h z15_cmdq.h z15_p22.h c11b_qwen_ops.h c12_qwen_ref.h $(OUT)/c11b_rope_words.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I"$(OUT)" -c "$<" -o "$@"

$(OUT)/c11b_qwen_ref.o: c11_qwen_ref.c qwen_group_dot.h c11_qwen_ref.h c12_qwen_ref.h c12_qwen_cache.h c21_qwen_p21a.inc p21a_epilogue.h c11b_reference.inc c11b_qwen_ops.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DYSYX_C11B_NATIVE -c "$<" -o "$@"

$(OUT)/c11b_qwen_chat.o: c11_qwen_chat.c c11b_qwen_z15_cmdq.h z15_cmdq.h hal_reference_c6.h z15_exec_option.h c11_qwen_ref.h c12_qwen_ref.h c11_qwen_bpe.h c11b_qwen_ops.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DYSYX_C11B_NATIVE -c "$<" -o "$@"

$(OUT)/z15_qwen25_chat: $(addprefix $(OUT)/,c11b_qwen_chat.o c11b_qwen_ref.o c11_qwen_bpe.o c11b_qwen_ops.o c11b_qwen_z15.o z15_p22.o z15_cmdq.o hal_linux_uio.o z15_dualhp.o hal_reference_c6.o)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

.PHONY: c12-check
c12-check: $(OUT)/test-c12-cache $(OUT)/test-c12-turbo
	"$(OUT)/test-c12-cache"
	"$(OUT)/test-c12-turbo"

$(OUT)/test-c12-cache: tests/c12_qwen_cache.c c12_qwen_cache.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. "$<" $(LDFLAGS) $(LDLIBS) -o "$@"

$(OUT)/test-c12-turbo: tests/c12_qwen_turbo.c $(addprefix $(OUT)/,c11b_qwen_ref.o c11b_qwen_ops.o c11b_qwen_z15.o z15_p22.o z15_cmdq.o z15_dualhp.o)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DYSYX_C11B_NATIVE -I. $^ $(LDFLAGS) $(LDLIBS) -o "$@"

.PHONY: c14-check
c14-check: $(OUT)/test-c14-projection
	"$(OUT)/test-c14-projection"

$(OUT)/test-c14-projection: tests/c14_p17_projection.c $(addprefix $(OUT)/,c11b_qwen_ref.o c11b_qwen_ops.o c11b_qwen_z15.o z15_p22.o z15_cmdq.o z15_dualhp.o)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $^ $(LDFLAGS) $(LDLIBS) -o "$@"

$(OUT)/ysyx_rt.o $(OUT)/z15_cmdq.o $(OUT)/hal_reference_c6.o $(OUT)/hal_linux_uio.o: z15_cmdq.h
$(addprefix $(OUT)/,ysyx_run.o ysyx_yolo26n_cli.o c10_benchmark.o c10_service.o): z15_exec_option.h

.PHONY: c15-check
c15-check: $(OUT)/test-c15-cmdq
	"$<"

$(OUT)/test-c15-cmdq: tests/c15_cmdq.c $(addprefix $(OUT)/,z15_cmdq.o hal_reference_c6.o)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $^ $(LDFLAGS) $(LDLIBS) -o "$@"

.PHONY: c15-wait-check
c15-wait-check: $(OUT)/test-c15-wait
	"$<"

$(OUT)/test-c15-wait: tests/c15_wait.c $(OUT)/z15_cmdq.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $^ $(LDFLAGS) \
	      -Wl,--wrap=nanosleep -Wl,--wrap=clock_gettime $(LDLIBS) -o "$@"

$(addprefix $(OUT)/,c11_qwen_ref.o c11b_qwen_ref.o c11_qwen_chat.o c11b_qwen_chat.o c10_pixels.o ysyx_yolo26n_api.o test-c12-cache): c17_simd.h

.PHONY: c18b-uio-check
c18b-uio-check: $(OUT)/test-c18b-uio
	"$<"

$(OUT)/test-c18b-uio: tests/c18b_uio.c hal_linux_uio.c ysyx_rt.h z15_regs.h z15_cmdq.h include/valence_cbuf_uapi.h $(OUT)/z15_dualhp.o | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(LDFLAGS) "$<" "$(OUT)/z15_dualhp.o" $(LDLIBS) -o "$@"

.PHONY: c18b-kv-check
c18b-kv-check: $(OUT)/test-c18b-kv
	"$<" ../deploy/z15_board_kit/cases/60-tinylm-chat/program.yhb

$(OUT)/test-c18b-kv: tests/c18b_kv_route.c $(OUT)/z15_cmdq.o ysyx_rt.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $(filter-out ysyx_rt.c,$^) $(LDLIBS) -o "$@"

.PHONY: c18b-uio-bench
c18b-uio-bench: $(OUT)/z15_uio_read_bench

$(OUT)/z15_uio_read_bench: $(OUT)/z15_uio_read_bench.o $(OUT)/hal_linux_uio.o $(OUT)/z15_dualhp.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

.PHONY: c18b-kernel-check
c18b-kernel-check: $(OUT)/test-c18b-kernels
	"$<"

$(OUT)/test-c18b-kernels: tests/c18b_kernels.c hal_reference_c6.c $(OUT)/c11b_rope_words.h $(OUT)/z15_cmdq.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I"$(OUT)" $(LDFLAGS) "$<" "$(OUT)/z15_cmdq.o" $(LDLIBS) -o "$@"

$(OUT)/hal_linux_uio.o: include/valence_cbuf_uapi.h

.PHONY: c18c-check
c18c-check: $(OUT)/test-c18c-cbuf $(OUT)/test-c18c-kv-probe
	"$(OUT)/test-c18c-cbuf"
	"$(OUT)/test-c18c-kv-probe" ../deploy/z15_board_kit/cases/60-tinylm-chat/program.yhb

$(OUT)/test-c18c-cbuf: tests/c18c_cbuf.c hal_linux_uio.c include/valence_cbuf_uapi.h $(OUT)/z15_dualhp.o | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(LDFLAGS) "$<" "$(OUT)/z15_dualhp.o" -Wl,--wrap=open,--wrap=ioctl,--wrap=fopen,--wrap=opendir,--wrap=readdir,--wrap=closedir,--wrap=flock,--wrap=mmap,--wrap=munmap,--wrap=close $(LDLIBS) -o "$@"

$(OUT)/test-c18c-kv-probe: tests/c18c_kv_probe.c $(OUT)/libysyx_rt.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $^ $(LDLIBS) -o "$@"

$(addprefix $(OUT)/,c11_qwen_ref.o c11b_qwen_ref.o c11_qwen_chat.o c11b_qwen_chat.o c11b_qwen_z15.o): c18c_profile.h

c18c-check: c18c-math-check
.PHONY: c18c-math-check
c18c-math-check: $(OUT)/test-c18c-math
	"$<"

$(OUT)/test-c18c-math: tests/c18c_math.c c11_qwen_ref.c c12_qwen_ref.h c17_simd.h c18c_profile.h c21_qwen_p21a.inc p21a_epilogue.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(LDFLAGS) "$<" $(LDLIBS) -o "$@"

$(addprefix $(OUT)/,z15_dualhp.o hal_linux_uio.o): z15_dualhp.h z15_cmdq.h

.PHONY: c19-dualhp-bench
c19-dualhp-bench: $(OUT)/z15_dualhp_bench

$(OUT)/z15_dualhp_bench: $(addprefix $(OUT)/,z15_dualhp_bench.o z15_dualhp.o hal_linux_uio.o)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o "$@"

$(OUT)/z15_dualhp_bench.o: z15_dualhp.h z15_cmdq.h
$(addprefix $(OUT)/,c11b_qwen_chat.o c10_service.o c10_benchmark.o ysyx_run.o): z15_dualhp.h

.PHONY: c19-check
c19-check: $(OUT)/test-c19-dualhp
	"$<"

$(OUT)/test-c19-dualhp: tests/c19_dualhp.c ysyx_rt.c $(OUT)/z15_dualhp.o $(OUT)/z15_cmdq.o z15_exec_option.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $(filter-out %.h ysyx_rt.c,$^) -Wl,--wrap=clock_gettime $(LDLIBS) -o "$@"

$(OUT)/z15_p22.o: z15_p22.h z15_cmdq.h

.PHONY: c22-check
c22-check: $(OUT)/test-c22-p22
	"$<"

$(OUT)/test-c22-p22: tests/c22_p22_unit.c $(OUT)/z15_cmdq.o $(OUT)/z15_p22.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I. $(LDFLAGS) $^ $(LDLIBS) -o "$@"
