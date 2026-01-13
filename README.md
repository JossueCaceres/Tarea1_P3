# Tensor++ - Librería de Tensores en C++

**Curso:** Programación III (CS2013)  
**Tarea:** #1 - Tensor++  

## Descripción

Librería en C++ para manejar tensores de hasta 3 dimensiones con operaciones matemáticas avanzadas. Implementa gestión de memoria dinámica (RAII), sobrecarga de operadores y polimorfismo.

## Estructura del Proyecto

```
├── Tensor.h       # Declaraciones
├── Tensor.cpp     # Implementación
└── main.cpp       # Pruebas y aplicación
```

## Compilación

**Windows/Linux/macOS:**
```bash
g++ -std=c++11 -o tensor_app main.cpp Tensor.cpp
./tensor_app
```

## Funcionalidades Implementadas

- **Creación de tensores:** `zeros()`, `ones()`, `random()`, `arange()`
- **Operaciones:** `+`, `-`, `*` (elemento a elemento y escalar)
- **Transformaciones:** `view()`, `unsqueeze()`, `concat()`
- **Álgebra lineal:** `dot()`, `matmul()`
- **Activaciones:** `ReLU`, `Sigmoid` (polimorfismo con clase base abstracta)
- **Aplicación:** Red neuronal simulada (1000×20×20 → 1000×10)

## Ejemplo de Uso

```cpp
Tensor A = Tensor::ones({2, 3});
Tensor B = Tensor::random({3, 2}, 0.0, 1.0);
Tensor C = matmul(A, B);

ReLU relu;
Tensor D = C.apply(relu);
```

## Detalles Técnicos

- **Memoria:** Array contiguo `double*` con RAII
- **Rule of Five:** Constructores de copia/movimiento completos
- **Validaciones:** Compatibilidad dimensional en todas las operaciones
