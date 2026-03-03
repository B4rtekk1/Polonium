# Struktura Operatorów Tensor

## Organizacja Plików

Implementacje operatorów klasy `Tensor` zostały podzielone na kategorie w katalogu `src/core/ops/`:

### 📁 `src/core/ops/arithmetic.cpp`
Operatory arytmetyczne:
- **Binarne**: `+`, `-`, `*`, `/` (tensor-tensor z broadcast)
- **Unarne**: `-` (negacja)
- **Skalarne**: `+`, `-`, `*`, `/` (tensor-scalar)
- **In-place**: `+=`, `-=`, `*=`, `/=`

### 📁 `src/core/ops/comparison.cpp`
Operatory porównania:
- `==` (równość)
- `!=` (nierówność)
- `<` (mniejsze niż)
- `<=` (mniejsze lub równe)
- `>` (większe niż)
- `>=` (większe lub równe)

Wszystkie zwracają tensor typu `DType::BOOL`.

### 📁 `src/core/ops/matmul.cpp`
Operacje mnożenia macierzy:
- `matmul()` - mnożenie macierzy
  - Obecnie wspiera tylko 2D (prostą wersję CPU)
  - Batched matmul do implementacji

### 📁 `src/core/ops/reduction.cpp`
Operacje redukcji:
- `sum()` - suma elementów
- `mean()` - średnia elementów
- `max()` - maksimum
- `min()` - minimum

Każda operacja wspiera:
- Redukcję całkowitą (`dim=-1`)
- Redukcję wzdłuż wymiaru
- Opcję `keepdim`

## Deklaracje

Wszystkie deklaracje pozostają w pliku nagłówkowym:
- `include/polonium/tensor.h` - deklaracje metod

## Kompilacja

Pliki są automatycznie dołączane w `CMakeLists.txt`:
```cmake
add_library(Polonium SHARED 
    # ... inne pliki ...
    src/core/ops/arithmetic.cpp
    src/core/ops/comparison.cpp
    src/core/ops/matmul.cpp
    src/core/ops/reduction.cpp
)
```

## Status Implementacji

✅ **Zaimplementowane**:
- Wszystkie operatory arytmetyczne
- Wszystkie operatory porównania
- Podstawowy matmul (2D)
- Wszystkie operacje redukcji

⚠️ **Ograniczenia**:
- Większość operacji działa tylko na CPU
- Wspierane typy: głównie `FLOAT32` i `INT32`
- Matmul nie jest zoptymalizowany
- Brak wsparcia dla batched matmul

🔜 **Do zaimplementowania**:
- Wsparcie CUDA dla wszystkich operacji
- Optymalizacja matmul (np. przez BLAS)
- Batched matmul
- Wsparcie dla wszystkich typów danych
- Backward pass dla autograd

## Przykład Użycia

```cpp
Tensor a = ones({3, 3}, DType::FLOAT32, Device::cpu());
Tensor b = full({3, 3}, 2.0f, DType::FLOAT32, Device::cpu());

// Arytmetyka
Tensor c = a + b;      // element-wise addition
Tensor d = a * 2.0f;   // scalar multiplication
a += b;                // in-place addition

// Porównania
Tensor mask = a > b;   // boolean tensor

// Matmul
Tensor e = a.matmul(b);

// Redukcje
Tensor sum_all = a.sum();           // suma wszystkich elementów
Tensor sum_dim0 = a.sum(0);         // suma wzdłuż wymiaru 0
Tensor mean_val = a.mean(-1, true); // średnia z keepdim
```

