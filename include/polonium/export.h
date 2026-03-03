// include/polonium/export.h
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once

// Makra eksportujące symbole dla DLL w Windows
#if defined(_WIN32) || defined(_WIN64)
    #ifdef Polonium_EXPORTS
        #define POLONIUM_API __declspec(dllexport)
    #else
        #define POLONIUM_API __declspec(dllimport)
    #endif
#else
    #define POLONIUM_API
#endif

