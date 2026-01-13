#include "Tensor.h"
#include <iostream>
#include <iomanip>

using namespace std;

int main() {
    cout << "TENSOR++ - Libreria de Tensores" << endl << endl;

    // PRUEBAS BASICAS ====================
    cout << ">>> Prueba 1: Creacion de tensores" << endl;

    Tensor A = Tensor::zeros({2, 3});
    cout << "Tensor de ceros (2x3):" << endl;
    A.print();
    cout << endl;

    Tensor B = Tensor::ones({2, 3});
    cout << "Tensor de unos (2x3):" << endl;
    B.print();
    cout << endl;

    Tensor C = Tensor::arange(0, 6);
    cout << "Tensor arange(0, 6):" << endl;
    C.print();
    cout << endl;

    // OPERACIONES ARITMETICAS ====================
    cout << ">>> Prueba 2: Operaciones aritmeticas" << endl;

    Tensor D = Tensor::ones({3, 3});
    Tensor E = Tensor::ones({3, 3}) * 2.0;

    cout << "D (3x3 de unos):" << endl;
    D.print();

    cout << "E (3x3 de doses):" << endl;
    E.print();

    Tensor F = D + E;
    cout << "D + E:" << endl;
    F.print();

    Tensor G = E - D;
    cout << "E - D:" << endl;
    G.print();
    cout << endl;

    // VIEW Y UNSQUEEZE ====================
    cout << ">>> Prueba 3: View y unsqueeze" << endl;

    Tensor H = Tensor::arange(0, 12);
    cout << "Tensor original (12 elementos):" << endl;
    H.print();

    Tensor I = H.view({3, 4});
    cout << "Despues de view({3, 4}):" << endl;
    I.print();

    Tensor J = Tensor::arange(0, 3);
    cout << "Tensor 1D (3 elementos):" << endl;
    J.print();

    Tensor K = J.unsqueeze(0);
    cout << "Despues de unsqueeze(0) - shape (1,3):" << endl;
    K.print();

    Tensor L = J.unsqueeze(1);
    cout << "Despues de unsqueeze(1) - shape (3,1):" << endl;
    L.print();
    cout << endl;

    // CONCATENACION ====================
    cout << ">>> Prueba 4: Concatenacion" << endl;

    Tensor M = Tensor::ones({2, 3});
    Tensor N = Tensor::zeros({2, 3});
    Tensor O = Tensor::concat({M, N}, 0);

    cout << "Concatenacion en eje 0 (vertical):" << endl;
    O.print();
    cout << endl;

    // MATMUL ====================
    cout << ">>> Prueba 5: Multiplicacion matricial" << endl;

    Tensor P = Tensor::ones({2, 3});
    Tensor Q = Tensor::ones({3, 2}) * 2.0;

    cout << "Matriz P (2x3):" << endl;
    P.print();

    cout << "Matriz Q (3x2):" << endl;
    Q.print();

    Tensor R = matmul(P, Q);
    cout << "P @ Q (matmul):" << endl;
    R.print();
    cout << endl;

    // TRANSFORMACIONES ====================
    cout << ">>> Prueba 6: Transformaciones (ReLU y Sigmoid)" << endl;

    Tensor S = Tensor::arange(-5, 5).view({2, 5});
    cout << "Tensor original (-5 a 4):" << endl;
    S.print();

    ReLU relu;
    Tensor T = S.apply(relu);
    cout << "Despues de aplicar ReLU:" << endl;
    T.print();

    Sigmoid sigmoid;
    Tensor U = T.apply(sigmoid);
    cout << "Despues de aplicar Sigmoid:" << endl;
    U.print();
    cout << endl;

    // APLICACION OBLIGATORIA ====================
    cout << "\n>>> APLICACION: Simulacion de Red Neural" << endl << endl;

    cout << "Paso 1: Crear tensor de entrada (1000x20x20)" << endl;
    Tensor input = Tensor::random({1000, 20, 20}, 0.0, 1.0);
    cout << "Shape: [" << input.get_shape()[0] << ", "
         << input.get_shape()[1] << ", "
         << input.get_shape()[2] << "]" << endl << endl;

    cout << "Paso 2: Transformar a (1000x400) usando view" << endl;
    Tensor x1 = input.view({1000, 400});
    cout << "Shape: [" << x1.get_shape()[0] << ", "
         << x1.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 3: Multiplicar por matriz W1 (400x100)" << endl;
    Tensor W1 = Tensor::random({400, 100}, -0.1, 0.1);
    Tensor x2 = matmul(x1, W1);
    cout << "Shape: [" << x2.get_shape()[0] << ", "
         << x2.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 4: Sumar bias b1 (1x100)" << endl;
    Tensor b1 = Tensor::random({1, 100}, -0.01, 0.01);

    // Expandir b1 para broadcasting manual
    vector<double> b1_expanded;
    for (size_t i = 0; i < 1000; ++i) {
        for (size_t j = 0; j < 100; ++j) {
            b1_expanded.push_back(b1.get({0, j}));
        }
    }
    Tensor b1_full({1000, 100}, b1_expanded);
    Tensor x3 = x2 + b1_full;
    cout << "Shape: [" << x3.get_shape()[0] << ", "
         << x3.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 5: Aplicar ReLU" << endl;
    ReLU relu_activation;
    Tensor x4 = x3.apply(relu_activation);
    cout << "Shape: [" << x4.get_shape()[0] << ", "
         << x4.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 6: Multiplicar por matriz W2 (100x10)" << endl;
    Tensor W2 = Tensor::random({100, 10}, -0.1, 0.1);
    Tensor x5 = matmul(x4, W2);
    cout << "Shape: [" << x5.get_shape()[0] << ", "
         << x5.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 7: Sumar bias b2 (1x10)" << endl;
    Tensor b2 = Tensor::random({1, 10}, -0.01, 0.01);

    vector<double> b2_expanded;
    for (size_t i = 0; i < 1000; ++i) {
        for (size_t j = 0; j < 10; ++j) {
            b2_expanded.push_back(b2.get({0, j}));
        }
    }
    Tensor b2_full({1000, 10}, b2_expanded);
    Tensor x6 = x5 + b2_full;
    cout << "Shape: [" << x6.get_shape()[0] << ", "
         << x6.get_shape()[1] << "]" << endl << endl;

    cout << "Paso 8: Aplicar Sigmoid" << endl;
    Sigmoid sigmoid_activation;
    Tensor output = x6.apply(sigmoid_activation);
    cout << "Shape: [" << output.get_shape()[0] << ", "
         << output.get_shape()[1] << "]" << endl << endl;

    cout << "\n>>> RESULTADO FINAL" << endl;
    cout << "Output shape: [" << output.get_shape()[0] << ", "
         << output.get_shape()[1] << "]" << endl;

    cout << "\nPrimeras 5 predicciones:" << endl;
    cout << "[" << endl;
    for (size_t i = 0; i < 5; ++i) {
        cout << "  [";
        for (size_t j = 0; j < 10; ++j) {
            cout << fixed << setprecision(4) << output.get({i, j});
            if (j < 9) cout << ", ";
        }
        cout << "]";
        if (i < 4) cout << ",";
        cout << endl;
    }
    cout << "]" << endl << endl;

    return 0;
}
