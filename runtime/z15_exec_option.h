#ifndef YSYX_Z15_EXEC_OPTION_H
#define YSYX_Z15_EXEC_OPTION_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int z15_exec_option(int *argc, char **argv)
{
    const char *mode = NULL, *dual_hp = NULL, *gpu_offload = NULL, *epilogue = NULL;
    int out = 1;
    for (int i = 1; i < *argc; ++i) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--")) {
            while (i < *argc)
                argv[out++] = argv[i++];
            break;
        }
        if (!strcmp(arg, "--exec-stats")) {
            if (setenv("YSYX_CMDQ_STATS", "1", 1))
                return -1;
            continue;
        }
        if (!strcmp(arg, "--p21a-epilogue") || !strncmp(arg, "--p21a-epilogue=", 16)) {
            if (arg[15] == '=')
                epilogue = arg + 16;
            else if (++i < *argc)
                epilogue = argv[i];
            else
                return -1;
            if (strcmp(epilogue, "auto") && strcmp(epilogue, "on") && strcmp(epilogue, "off"))
                return -1;
            continue;
        }
        if (!strcmp(arg, "--gpu-offload") || !strncmp(arg, "--gpu-offload=", 14)) {
            if (arg[13] == '=')
                gpu_offload = arg + 14;
            else if (++i < *argc)
                gpu_offload = argv[i];
            else
                goto bad_gpu;
            if (strcmp(gpu_offload, "auto") && strcmp(gpu_offload, "on") && strcmp(gpu_offload, "off"))
                goto bad_gpu;
            continue;
        }
        if (!strcmp(arg, "--dual-hp") || !strncmp(arg, "--dual-hp=", 10)) {
            if (arg[9] == '=')
                dual_hp = arg + 10;
            else if (++i < *argc)
                dual_hp = argv[i];
            else
                goto bad_hp;
            if (strcmp(dual_hp, "off") && strcmp(dual_hp, "auto") &&
                strcmp(dual_hp, "on") && strcmp(dual_hp, "stripe4k"))
                goto bad_hp;
            continue;
        }
        if (!strcmp(arg, "--exec-mode")) {
            if (++i >= *argc)
                goto bad;
            mode = argv[i];
        } else if (!strncmp(arg, "--exec-mode=", 12)) {
            mode = arg + 12;
        } else {
            argv[out++] = argv[i];
            continue;
        }
        if (strcmp(mode, "auto") && strcmp(mode, "cmdq") && strcmp(mode, "mmio") &&
            strcmp(mode, "p18b") && strcmp(mode, "p19a") && strcmp(mode, "p20a-tma") &&
            strcmp(mode, "p20a-coalesced"))
            goto bad;
    }
    if ((mode && setenv("YSYX_EXEC_MODE", mode, 1)) ||
        (dual_hp && setenv("YSYX_DUAL_HP", dual_hp, 1)) ||
        (gpu_offload && setenv("YSYX_GPU_OFFLOAD", gpu_offload, 1)) ||
        (epilogue && setenv("YSYX_P21A_EPILOGUE", epilogue, 1)))
        return -1;
    argv[out] = NULL;
    *argc = out;
    return 0;
bad:
    fputs("--exec-mode requires auto, p18b, p19a, p20a-tma, p20a-coalesced, cmdq or mmio\n", stderr);
    return -1;
bad_gpu:
    fputs("--gpu-offload requires auto, on or off\n", stderr);
    return -1;
bad_hp:
    fputs("--dual-hp requires off, auto, on or stripe4k\n", stderr);
    return -1;
}

#endif
