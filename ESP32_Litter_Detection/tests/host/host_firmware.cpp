// PC build of the real firmware state machine (device_app.h) behind a pseudo-terminal, so the
// real PC client (pc_app/serial_client.py) can talk to it like to an ESP32 on a COM port.
// Prints the pty path on stdout, then serves forever.
//
// Options (fault injection for tests):
//   --fail-alloc-above N   every allocation larger than N bytes fails
//   --fail-invoke          inference always fails
//   --no-arena             tensor arena allocation fails (model not ready)
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "device_app.h"

static uint64_t now_us() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000u + static_cast<uint64_t>(ts.tv_nsec / 1000);
}

class PtyHal : public Hal {
public:
    int fd = -1;
    size_t fail_above = static_cast<size_t>(-1);

    size_t read(uint8_t* buf, size_t max) override {
        pollfd p = {fd, POLLIN, 0};
        if (::poll(&p, 1, 0) <= 0 || !(p.revents & POLLIN)) return 0;
        const ssize_t n = ::read(fd, buf, max);
        return n > 0 ? static_cast<size_t>(n) : 0;
    }
    void write(const uint8_t* data, size_t len) override {
        while (len) {
            const ssize_t n = ::write(fd, data, len);
            if (n <= 0) {
                usleep(1000);
                continue;
            }
            data += n;
            len -= static_cast<size_t>(n);
        }
    }
    uint32_t millis() override { return static_cast<uint32_t>(now_us() / 1000u); }
    uint32_t micros() override { return static_cast<uint32_t>(now_us()); }
    void* alloc_large(size_t bytes) override {
        if (bytes > fail_above) return nullptr;
        return aligned_alloc(16, (bytes + 15u) & ~static_cast<size_t>(15u));
    }
    void release(void* p) override { free(p); }
    void yield() override {}
    void memory_stats(uint32_t& psram_total, uint32_t& psram_free, uint32_t& heap_free) override {
        psram_total = 8u * 1024u * 1024u;
        psram_free = 8u * 1024u * 1024u;
        heap_free = 300u * 1024u;
    }
};

static PtyHal g_hal;
static InferenceEngine g_engine;
static DeviceApp g_app(g_hal, g_engine);

int main(int argc, char** argv) {
    bool no_arena = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--fail-alloc-above") && i + 1 < argc) g_hal.fail_above = strtoul(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--fail-invoke")) g_engine.fail_invoke = true;
        else if (!strcmp(argv[i], "--no-arena")) no_arena = true;
    }
    const int master = posix_openpt(O_RDWR | O_NOCTTY);
    if (master < 0 || grantpt(master) || unlockpt(master)) return 1;
    const char* name = ptsname(master);
    // Configure the slave side as a raw line BEFORE anything is written (no echo, no CR/LF
    // translation), and keep it open so the master never sees EIO between client sessions.
    const int slave = open(name, O_RDWR | O_NOCTTY);
    termios t;
    tcgetattr(slave, &t);
    cfmakeraw(&t);
    tcsetattr(slave, TCSANOW, &t);
    g_hal.fd = master;
    printf("%s\n", name);
    fflush(stdout);

    static uint8_t arena[1024];
    g_engine.begin(nullptr, no_arena ? nullptr : arena, sizeof(arena), "host heap");
    g_app.begin();
    for (;;) {
        g_app.poll();
        usleep(200);
    }
}
