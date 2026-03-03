// example/test_operators.cpp
// Przykład użycia operatorów Tensor
//
// Aby skompilować i uruchomić ten przykład:
// 1. Dodaj ten plik do CMakeLists.txt
// 2. Zlinkuj z biblioteką Polonium
//

#include "../include/polonium/tensor.h"
#include <iostream>

int main() {
    std::cout << "=== Test Operatorów Tensor ===" << std::endl;

    // Tworzenie tensorów
    Tensor a = ones({2, 3}, DType::FLOAT32, Device::cpu());
    Tensor b = full({2, 3}, 2.0f, DType::FLOAT32, Device::cpu());

    std::cout << "\nTensor a (ones):" << std::endl;
    a.print();

    std::cout << "\nTensor b (full of 2.0):" << std::endl;
    b.print();

    // Test arytmetyki
    std::cout << "\n--- Operatory Arytmetyczne ---" << std::endl;

    Tensor c = a + b;
    std::cout << "\na + b:" << std::endl;
    c.print();

    Tensor d = b - a;
    std::cout << "\nb - a:" << std::endl;
    d.print();

    Tensor e = a * b;
    std::cout << "\na * b (element-wise):" << std::endl;
    e.print();

    Tensor f = b / a;
    std::cout << "\nb / a:" << std::endl;
    f.print();

    // Test operatorów skalarnych
    std::cout << "\n--- Operatory Skalarne ---" << std::endl;

    Tensor g = a + 5.0f;
    std::cout << "\na + 5.0:" << std::endl;
    g.print();

    Tensor h = b * 3.0f;
    std::cout << "\nb * 3.0:" << std::endl;
    h.print();

    // Test porównań
    std::cout << "\n--- Operatory Porównania ---" << std::endl;

    Tensor cmp1 = a < b;
    std::cout << "\na < b:" << std::endl;
    cmp1.print();

    Tensor cmp2 = a == a;
    std::cout << "\na == a:" << std::endl;
    cmp2.print();

    // Test redukcji
    std::cout << "\n--- Operacje Redukcji ---" << std::endl;

    Tensor sum_all = b.sum();
    std::cout << "\nsum(b): " << sum_all.item() << std::endl;

    Tensor mean_all = b.mean();
    std::cout << "mean(b): " << mean_all.item() << std::endl;

    Tensor max_all = b.max();
    std::cout << "max(b): " << max_all.item() << std::endl;

    // Test matmul
    std::cout << "\n--- Mnożenie Macierzy ---" << std::endl;

    Tensor m1 = ones({2, 3}, DType::FLOAT32, Device::cpu());
    Tensor m2 = full({3, 2}, 2.0f, DType::FLOAT32, Device::cpu());

    Tensor result = m1.matmul(m2);
    std::cout << "\nmatmul([2,3], [3,2]) -> [2,2]:" << std::endl;
    result.print();

    std::cout << "\n=== Test zakończony ===" << std::endl;

    return 0;
}

