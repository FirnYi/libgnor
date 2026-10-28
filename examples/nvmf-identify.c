#include "libnvmf/nvmf.h"

#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void print_usage(void)
{
    printf("Usage:\n");
    printf("\t--transport=\n");
    printf("\t--traddr=\n");
    printf("\t--trsvcid=\n");
    printf("\t--nqn=\n");
    printf("\t--kato=\n");
}

int main(int argc, char *argv[])
{
    nvmf_ctrl_t ctrl;
    nvmf_options_t options;
    const char *transport = "rdma";
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    unsigned int kato_ms = 0;
    int kato_set = 0;
    int long_index = 0, opt;
    int ret;

    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"kato", required_argument, 0, 'k'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:k:h", long_options, &long_index)) != -1) {
        switch (opt) {
        case 'T':
            transport = optarg;
            break;
        case 'a':
            traddr = optarg;
            break;
        case 's':
            trsvcid = optarg;
            break;
        case 'n':
            nqn = optarg;
            break;
        case 'k':
            kato_ms = (unsigned int)atoi(optarg);
            kato_set = 1;
            break;
        case 'h':
        default:
            print_usage();
            return 0;
        }
    }

    if (!traddr || !trsvcid || !nqn) {
        printf("Missing traddr/trsvcid/nqn\n");
        return 1;
    }

    options = nvmf_options_init();
    if (!options) {
        printf("nvmf_options_init failed\n");
        return 1;
    }

    ret = nvmf_options_set_transport(options, transport);
    ret |= nvmf_options_set_traddr(options, traddr);
    ret |= nvmf_options_set_trsvcid(options, trsvcid);
    ret |= nvmf_options_set_trnqn(options, nqn);
    if (ret) {
        printf("nvmf_options_set_xxx failed\n");
        nvmf_options_free(options);
        return 1;
    }

    if (kato_set) {
        nvmf_options_set_kato(options, kato_ms);
    }
    nvmf_options_set_max_channels(options, 0);

    ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        printf("nvmf_ctrl_create failed\n");
        nvmf_options_free(options);
        return 1;
    }

    {
        printf("transport: %s\n", transport);
        printf("traddr: %s\n", traddr);
        printf("trsvcid: %s\n", trsvcid);
        printf("nqn: %s\n", nqn);
        printf("cntlid: %u\n", nvmf_ctrl_cntlid(ctrl));
        printf("sn: %s\n", nvmf_ctrl_sn(ctrl));
        printf("mn: %s\n", nvmf_ctrl_mn(ctrl));
        printf("nn: %u\n", nvmf_ctrl_nn(ctrl));
        printf("vwc: %u\n", nvmf_ctrl_vwc(ctrl));
        printf("oncs: 0x%x\n", nvmf_ctrl_oncs(ctrl));
        printf("mdts: %u\n", nvmf_ctrl_mdts(ctrl));
        printf("max_iov: %d\n", nvmf_max_iov(ctrl));
        printf("dsm_segments: %u\n", nvmf_ctrl_dsm_segments(ctrl));
        printf("ns_count: %u\n", nvmf_ns_count(ctrl));
        for (unsigned int idx = 0; idx < nvmf_ns_count(ctrl); idx++) {
            unsigned int nsid = nvmf_ns_nsid(ctrl, idx);
            unsigned char lbads = nvmf_ns_lbads(ctrl, nsid);
            unsigned long nsze = nvmf_ns_nsze(ctrl, nsid);
            unsigned long long lba_bytes = 1ULL << lbads;
            unsigned long long ns_bytes = lba_bytes * (unsigned long long)nsze;

            printf("ns[%u].nsid: %u\n", idx, nsid);
            printf("ns[%u].lbads: %u\n", idx, (unsigned int)lbads);
            printf("ns[%u].nsze: %lu\n", idx, nsze);
            printf("ns[%u].size_bytes: %llu\n", idx, ns_bytes);
        }
    }

    nvmf_ctrl_release(ctrl);
    nvmf_options_free(options);
    return 0;
}
