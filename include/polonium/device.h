// include/polonium/device.h
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once
#include <string>
#include <stdexcept>
#include <cstdint>

enum class DeviceType : uint8_t {
    CPU,
    CUDA
};

struct Device {
    DeviceType type;
    int16_t id;

    constexpr Device() : type(DeviceType::CPU), id(0) {}

    constexpr Device(DeviceType type, int16_t id = 0) : type(type), id(id) {}

    static constexpr Device cpu() { return Device(DeviceType::CPU, 0); }
    static constexpr Device cuda(int16_t id = 0) {return Device(DeviceType::CUDA, id);}

    bool operator==(const Device& other) const {
        return type == other.type && id == other.id;
    }
    bool operator!=(const Device& other) const {
        return !(*this == other);
    }

    bool is_cpu() const {
        return type == DeviceType::CPU;
    }

    bool is_cuda() const {
        return type == DeviceType::CUDA;
    }

    std::string str() const {
        if (type == DeviceType::CPU) {
            return "cpu";
        } else if (type == DeviceType::CUDA) {
            return "cuda:" + std::to_string(id);
        }
        return "unknown";
    }
};

inline Device parse_device(const std::string& s) {
    if (s == "cpu") {
        return Device::cpu();
    } else if (s.rfind("cuda:", 0) == 0) {
        int16_t id = std::stoi(s.substr(5));
        return Device::cuda(id);
    }
    throw std::invalid_argument("Invalid device string: " + s);
}