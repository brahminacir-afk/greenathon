#pragma once
#include <stddef.h>
#include <stdint.h>
unsigned long millis();
void delay(uint32_t ms);
typedef uint32_t TickType_t;
void vTaskDelay(TickType_t ticks);
class SerialStub {
public:
    void begin(unsigned long baud);
    size_t setRxBufferSize(size_t n);
    int available();
    size_t read(uint8_t* buffer, size_t size);
    size_t write(const uint8_t* buffer, size_t size);
    explicit operator bool() const;
};
extern SerialStub Serial;
class EspClass {
public:
    uint32_t getPsramSize();
    uint32_t getFreePsram();
    uint32_t getFreeHeap();
};
extern EspClass ESP;
