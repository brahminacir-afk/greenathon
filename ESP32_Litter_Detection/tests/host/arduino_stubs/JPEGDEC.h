#pragma once
#include <stdint.h>
// Subset of JPEGDEC 1.8.x (bitbank2) used by the firmware.
enum { RGB565_LITTLE_ENDIAN = 0, RGB565_BIG_ENDIAN, RGB8888, EIGHT_BIT_GRAYSCALE };
#define JPEG_SCALE_HALF 2
#define JPEG_SCALE_QUARTER 4
#define JPEG_SCALE_EIGHTH 8
#define JPEG_SUCCESS 0
#define JPEG_INVALID_PARAMETER 1
#define JPEG_DECODE_ERROR 2
#define JPEG_UNSUPPORTED_FEATURE 3
#define JPEG_INVALID_FILE 4
#define JPEG_ERROR_MEMORY 5
typedef struct jpeg_draw_tag {
    int x, y;
    int iWidth, iHeight;
    int iWidthUsed;
    int iBpp;
    uint16_t* pPixels;
    void* pUser;
} JPEGDRAW;
typedef int(JPEG_DRAW_CALLBACK)(JPEGDRAW* pDraw);
class JPEGDEC {
public:
    int openRAM(uint8_t* pData, int iDataSize, JPEG_DRAW_CALLBACK* pfnDraw);
    void close();
    int decode(int x, int y, int iOptions);
    void setPixelType(int iType);
    void setUserPointer(void* p);
    int getLastError();
    int getWidth();
    int getHeight();
};
