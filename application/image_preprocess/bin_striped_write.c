/*
 * Read a local binary file and write it to an NVMf subsystem using libnvmf (CPU path).
 *
 * Striping: with N discovered namespaces (index order 0..N-1), logical page P maps to
 * namespace index (P % N) at local page (P / N), i.e. byte offset (P / N) * page_size
 * within that namespace (libnvmf uses byte offsets; one 4KiB logical page may span
 * multiple LBAs when LBA size is smaller than page_size, e.g. 512B LBA -> 8 LBAs).
 */

#include "libnvmf/nvmf.h"

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define DEFAULT_INPUT "/home/yi/dputest/cudatest/libnvmf/application/image_preprocess/imagenet.bin"

struct io_slot {
    void *buf;
    int flags;
    struct iovec iov;
    volatile int done;
    unsigned short status;
    nvmf_req_t req;
    int active;
};

struct ns_info {
    unsigned int nsid;
    unsigned long long capacity_bytes;
};

static void write_cb(unsigned short status, void *opaque)
{
    struct io_slot *slot = (struct io_slot *)opaque;

    slot->status = status;
    slot->done = 1;
}

static void print_usage(const char *argv0)
{
    printf("Usage: %s --traddr=HOST --trsvcid=PORT --nqn=NQN [options]\n", argv0);
    printf("Options:\n");
    printf("  --transport=NAME   default: rdma\n");
    printf("  --input=PATH       input file (default: %s)\n", DEFAULT_INPUT);
    printf("  --page-size=BYTES  logical stripe page (default: 4096); must be a multiple of each "
           "NS LBA size (e.g. 512B LBA -> one 4KiB write covers 8 LBAs)\n");
    printf("  --iodepth=N        async write queue depth (default: 32)\n");
    printf("  --kato=MS          keep-alive timeout ms (optional)\n");
}

static int open_and_map(const char *path, void **addr_out, size_t *size_out)
{
    int fd;
    struct stat st;
    void *p;

    fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "open %s: %s\n", path, strerror(errno));
        return -errno;
    }

    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        fprintf(stderr, "fstat: %s\n", strerror(e));
        return -e;
    }

    if (!S_ISREG(st.st_mode)) {
        close(fd);
        fprintf(stderr, "%s: not a regular file\n", path);
        return -EINVAL;
    }

    if (st.st_size == 0) {
        *addr_out = NULL;
        *size_out = 0;
        close(fd);
        return 0;
    }

    p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        int e = errno;
        close(fd);
        fprintf(stderr, "mmap: %s\n", strerror(e));
        return -e;
    }

    close(fd);
    *addr_out = p;
    *size_out = (size_t)st.st_size;
    return 0;
}

static void unmap_file(void *addr, size_t size)
{
    if (addr && size) {
        munmap(addr, size);
    }
}

static int wait_progress(nvmf_channel_t ch, nvmf_ctrl_t ctrl, int timeout_ms)
{
    struct pollfd pfds[2];
    int ret;

    pfds[0].fd = nvmf_channel_fd(ch);
    pfds[0].events = POLLIN;
    pfds[1].fd = nvmf_ctrl_fd(ctrl);
    pfds[1].events = POLLIN;

    ret = poll(pfds, 2, timeout_ms);
    if (ret < 0) {
        if (errno == EINTR) {
            return 0;
        }
        return -errno;
    }

    if (pfds[0].revents & POLLIN) {
        nvmf_channel_process(ch);
    }
    if (pfds[1].revents & POLLIN) {
        nvmf_ctrl_process(ctrl);
    }

    return 0;
}

int main(int argc, char *argv[])
{
    nvmf_ctrl_t ctrl = NULL;
    nvmf_channel_t ch = NULL;
    nvmf_options_t options = NULL;
    const char *transport = "rdma";
    const char *input_path = DEFAULT_INPUT;
    char *traddr = NULL;
    char *trsvcid = NULL;
    char *nqn = NULL;
    unsigned int kato_ms = 3000;
    unsigned int iodepth = 32;
    unsigned int page_size = 4096;
    int long_index = 0;
    int opt;
    int exit_code = 1;
    int mret;

    void *file_base = NULL;
    size_t file_size = 0;
    struct io_slot *slots = NULL;
    struct ns_info *nss = NULL;
    unsigned int n_ns = 0;

    static struct option long_options[] = {{"transport", required_argument, 0, 'T'},
                                           {"traddr", required_argument, 0, 'a'},
                                           {"trsvcid", required_argument, 0, 's'},
                                           {"nqn", required_argument, 0, 'n'},
                                           {"input", required_argument, 0, 'f'},
                                           {"page-size", required_argument, 0, 'p'},
                                           {"iodepth", required_argument, 0, 'd'},
                                           {"kato", required_argument, 0, 'k'},
                                           {"help", no_argument, 0, 'h'},
                                           {0, 0, 0, 0}};

    while ((opt = getopt_long(argc, argv, "T:a:s:n:f:p:d:k:h", long_options, &long_index)) != -1) {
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
        case 'f':
            input_path = optarg;
            break;
        case 'p':
            page_size = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'd':
            iodepth = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'k':
            kato_ms = (unsigned int)strtoul(optarg, NULL, 10);
            break;
        case 'h':
            print_usage(argv[0]);
            return 0;
        default:
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!traddr || !trsvcid || !nqn) {
        fprintf(stderr, "Missing --traddr, --trsvcid, or --nqn\n");
        print_usage(argv[0]);
        return 1;
    }

    if (!page_size || (page_size & (page_size - 1)) != 0) {
        fprintf(stderr, "--page-size must be a power of two and > 0\n");
        return 1;
    }

    if (!iodepth) {
        fprintf(stderr, "--iodepth must be > 0\n");
        return 1;
    }

    mret = open_and_map(input_path, &file_base, &file_size);
    if (mret) {
        return 1;
    }

    if (file_size % (size_t)page_size != 0) {
        fprintf(stderr,
                "File size %zu is not a multiple of page size %u (pad input or choose "
                "--page-size)\n",
                file_size, page_size);
        unmap_file(file_base, file_size);
        return 1;
    }

    options = nvmf_options_init();
    if (!options) {
        fprintf(stderr, "nvmf_options_init failed\n");
        unmap_file(file_base, file_size);
        return 1;
    }

    mret = nvmf_options_set_transport(options, transport);
    mret |= nvmf_options_set_traddr(options, traddr);
    mret |= nvmf_options_set_trsvcid(options, trsvcid);
    mret |= nvmf_options_set_trnqn(options, nqn);
    if (mret) {
        fprintf(stderr, "nvmf_options_set failed\n");
        nvmf_options_free(options);
        unmap_file(file_base, file_size);
        return 1;
    }

    nvmf_options_set_kato(options, kato_ms);

    nvmf_options_set_max_channels(options, 1);

    ctrl = nvmf_ctrl_create(options);
    if (!ctrl) {
        fprintf(stderr, "nvmf_ctrl_create failed\n");
        nvmf_options_free(options);
        unmap_file(file_base, file_size);
        return 1;
    }

    {
        unsigned int discovered = nvmf_ns_count(ctrl);
        unsigned int w = 0;

        nss = calloc(discovered, sizeof(*nss));
        if (!nss) {
            fprintf(stderr, "calloc nss failed\n");
            goto out;
        }

        for (unsigned int i = 0; i < discovered; i++) {
            unsigned int nsid = nvmf_ns_nsid(ctrl, i);
            unsigned char lbads;
            unsigned long nsze;
            unsigned long long cap;

            if (!nsid) {
                continue;
            }
            lbads = nvmf_ns_lbads(ctrl, nsid);
            nsze = nvmf_ns_nsze(ctrl, nsid);
            if (!lbads || !nsze) {
                continue;
            }
            {
                unsigned int lba_bytes = (1U << lbads);

                if (page_size % lba_bytes != 0) {
                    fprintf(stderr,
                            "Namespace nsid %u: --page-size %u must be a multiple of LBA size "
                            "%u bytes\n",
                            nsid, page_size, lba_bytes);
                    goto out;
                }
            }

            cap = (unsigned long long)nsze << lbads;
            nss[w].nsid = nsid;
            nss[w].capacity_bytes = cap;
            w++;
        }
        n_ns = w;
    }

    if (n_ns == 0) {
        fprintf(stderr, "No usable namespace (check discovery and LBA size)\n");
        goto out;
    }

    printf("Striping across %u namespace(s); logical page size %u bytes; file %zu bytes\n", n_ns,
           page_size, file_size);

    {
        uint64_t total_pages = (uint64_t)(file_size / (size_t)page_size);
        uint64_t p;

        for (p = 0; p < total_pages; p++) {
            unsigned int ns_idx = (unsigned int)(p % (uint64_t)n_ns);
            uint64_t local_page = p / (uint64_t)n_ns;
            unsigned long long offset = local_page * (unsigned long long)page_size;
            unsigned long long end = offset + (unsigned long long)page_size;
            unsigned long long cap = nss[ns_idx].capacity_bytes;

            if (end > cap) {
                fprintf(stderr,
                        "Logical page %" PRIu64 " would exceed nsid %u capacity (need %llu bytes "
                        "at offset %llu)\n",
                        p, nss[ns_idx].nsid, end, offset);
                goto out;
            }
        }
    }

    ch = nvmf_channel_create_cpu(ctrl);
    if (!ch) {
        fprintf(stderr, "nvmf_channel_create_cpu failed\n");
        goto out;
    }

    slots = calloc(iodepth, sizeof(*slots));
    if (!slots) {
        fprintf(stderr, "calloc slots failed\n");
        goto out;
    }

    for (unsigned int i = 0; i < iodepth; i++) {
        slots[i].buf = nvmf_mem_alloc(ch, page_size);
        if (slots[i].buf) {
            slots[i].flags = NVMF_MEM_REGISTERED;
        } else if (posix_memalign(&slots[i].buf, 4096, page_size) != 0) {
            fprintf(stderr, "buffer alloc failed\n");
            goto out;
        } else {
            slots[i].flags = 0;
        }
        slots[i].iov.iov_base = slots[i].buf;
        slots[i].iov.iov_len = page_size;
        slots[i].done = 0;
        slots[i].status = 0;
        slots[i].req = NULL;
        slots[i].active = 0;
    }

    {
        uint64_t total_pages = (uint64_t)(file_size / (size_t)page_size);
        uint64_t next_page = 0;
        unsigned int inflight = 0;
        int io_err = 0;

        while (next_page < total_pages || inflight > 0) {
            unsigned int i;

            for (i = 0; i < iodepth; i++) {
                struct io_slot *sl = &slots[i];

                if (sl->active && sl->done) {
                    if (sl->status) {
                        fprintf(stderr, "Write failed NVMe status 0x%x\n", sl->status);
                        io_err = 1;
                    }
                    nvmf_req_free(sl->req);
                    sl->req = NULL;
                    sl->active = 0;
                    sl->done = 0;
                    inflight--;
                }
            }

            if (io_err) {
                break;
            }

            while (next_page < total_pages && inflight < iodepth) {
                struct io_slot *sl = NULL;
                unsigned int ns_idx;
                uint64_t local_page;
                unsigned long long offset;
                unsigned int nsid;
                const unsigned char *src;

                for (i = 0; i < iodepth; i++) {
                    if (!slots[i].active) {
                        sl = &slots[i];
                        break;
                    }
                }
                if (!sl) {
                    break;
                }

                ns_idx = (unsigned int)(next_page % (uint64_t)n_ns);
                local_page = next_page / (uint64_t)n_ns;
                offset = local_page * (unsigned long long)page_size;
                nsid = nss[ns_idx].nsid;
                src = (const unsigned char *)file_base + next_page * (size_t)page_size;

                memcpy(sl->buf, src, page_size);
                sl->done = 0;
                sl->status = 0;
                sl->req = nvmf_cpu_write_async(ch, nsid, &sl->iov, 1, (unsigned long)offset,
                                               sl->flags, write_cb, sl);
                if (!sl->req) {
                    fprintf(stderr, "nvmf_cpu_write_async failed for page %" PRIu64 "\n", next_page);
                    io_err = 1;
                    break;
                }
                sl->active = 1;
                inflight++;
                next_page++;
            }

            if (io_err) {
                break;
            }

            if (inflight > 0) {
                mret = wait_progress(ch, ctrl, 100);
                if (mret < 0) {
                    fprintf(stderr, "poll/process: %d\n", mret);
                    io_err = 1;
                    break;
                }
            } else if (next_page >= total_pages) {
                break;
            }
        }

        /* Drain remaining completions */
        while (inflight > 0 && !io_err) {
            unsigned int di;

            for (di = 0; di < iodepth; di++) {
                struct io_slot *sl = &slots[di];

                if (sl->active && sl->done) {
                    if (sl->status) {
                        fprintf(stderr, "Write failed NVMe status 0x%x\n", sl->status);
                        io_err = 1;
                    }
                    nvmf_req_free(sl->req);
                    sl->req = NULL;
                    sl->active = 0;
                    sl->done = 0;
                    inflight--;
                }
            }
            if (io_err) {
                break;
            }
            mret = wait_progress(ch, ctrl, 1000);
            if (mret < 0) {
                fprintf(stderr, "poll/process: %d\n", mret);
                io_err = 1;
                break;
            }
        }

        exit_code = io_err ? 1 : 0;
        if (!io_err) {
            printf("Wrote %" PRIu64 " page(s) (%zu bytes) using P -> ns=P%%N, local_page=P/N\n",
                   (uint64_t)(file_size / (size_t)page_size), file_size);
        }
    }

out:
    if (slots) {
        for (unsigned int i = 0; i < iodepth; i++) {
            if (slots[i].req) {
                nvmf_req_free(slots[i].req);
            }
            if (slots[i].buf) {
                if (slots[i].flags & NVMF_MEM_REGISTERED) {
                    nvmf_mem_free(ch, slots[i].buf);
                } else {
                    free(slots[i].buf);
                }
            }
        }
        free(slots);
    }

    if (ch) {
        nvmf_channel_destroy(ch);
    }
    if (ctrl) {
        nvmf_ctrl_release(ctrl);
    }
    if (options) {
        nvmf_options_free(options);
    }
    free(nss);
    unmap_file(file_base, file_size);

    return exit_code;
}
