// g++  -std=c++17 -O3 -march=native -ffast-math dft_test.cpp -o dft_test.exe
#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <iomanip>

const double M_PI = 3.14159265358979323846;

int bit_reverse(int n, int bits) {
    int r = 0;
    for(int i = 0; i < bits; i++) {
        r = (r << 1) | (n & 1);
        n >>= 1;
    }
    return r;
}

void print_stage(const std::vector<std::complex<double>>& x, int stage) {
    std::cout << "Stage " << stage << ": ";
    for (auto& v : x) {
        std::cout << "(" << std::fixed << std::setprecision(2)
                  << v.real() << ", " << v.imag() << ") ";
    }
    std::cout << "\n";
}

void fft_dit(std::vector<std::complex<double>>& x) {
    int N = x.size();
    int M = std::log2(N);

    // 1) Bit-reverse input
    for (int i = 0; i < N; i++) {
        int j = bit_reverse(i, M);
        if (j > i) std::swap(x[i], x[j]);
    }

    print_stage(x, 0);

    // 2) Iterative FFT: combine in increasing block size
    for (int s = 1; s <= M; s++) {
        int m = 1 << s;      // block size
        int m2 = m >> 1;     // half block
        std::complex<double> wm(std::cos(2 * M_PI / m),
                                -std::sin(2 * M_PI / m));

        for (int k = 0; k < N; k += m) {
            std::complex<double> w(1, 0);
            for (int r = 0; r < m2; r++) {
                std::complex<double> t = w * x[k + r + m2];
                std::complex<double> u = x[k + r];

                x[k + r] = u + t;
                x[k + r + m2] = u - t;

                w *= wm;
            }
        }
        print_stage(x, s);
    }
}

void fft_dif(std::vector<std::complex<double>>& x) {
    int N = x.size();
    int M = std::log2(N);

    print_stage(x, 0);

    // DIF: start from largest block, shrink each stage
    for (int s = M; s >= 1; --s) {
        int m  = 1 << s;        // block size
        int m2 = m >> 1;        // half block
        // stage twiddle step
        std::complex<double> wm(std::cos(2 * M_PI / m),
                                -std::sin(2 * M_PI / m));

        for (int k = 0; k < N; k += m) {
            std::complex<double> w(1.0, 0.0);
            for (int r = 0; r < m2; ++r) {
                // read pair
                std::complex<double> u = x[k + r];
                std::complex<double> v = x[k + r + m2];

                // DIF butterfly: twiddle multiplies the LOWER OUTPUT (u - v)
                x[k + r]         = u + v;
                x[k + r + m2]    = (u - v) * w;

                // advance twiddle for next butterfly in this block
                w *= wm;
            }
        }
        print_stage(x, M - s + 1);
    }

    // Final bit-reversal to get natural-order spectrum
    for (int i = 0; i < N; ++i) {
        int j = bit_reverse(i, M);
        if (j > i) std::swap(x[i], x[j]);
    }
    print_stage(x, M + 1); // optional: show reordered output
}

void ifft_dit(std::vector<std::complex<double>>& X) {
    int N = X.size();
    int M = std::log2(N);

    // Conjugate
    for (auto &v : X) v = std::conj(v);

    // Forward DIT FFT
    fft_dit(X);

    // Conjugate again + scale
    for (auto &v : X) v = std::conj(v) / (double)N;
}

void ifft_dif(std::vector<std::complex<double>>& X) {
    int N = X.size();
    int M = std::log2(N);

    // Conjugate
    for (auto &v : X) v = std::conj(v);

    // Forward DIF FFT
    fft_dif(X);

    // Conjugate again + scale
    for (auto &v : X) v = std::conj(v) / (double)N;
}



int main() {
    std::vector<std::complex<double>> x = {
        1, 1, 1, 1, 1, 1, 1, 1
    };

    std::cout << "===== DIT FFT =====\n";
    auto X_dit = x;
    fft_dit(X_dit);
    ifft_dit(X_dit);

    std::cout << "\n===== DIF FFT =====\n";
    auto X_dif = x;
    fft_dif(X_dif);
    ifft_dif(X_dif);

    std::cout << "\nRecovered signal DIT-IFFT:\n";
    print_stage(X_dit, 999);

    std::cout << "\nRecovered signal DIF-IFFT:\n";
    print_stage(X_dif, 999);

    return 0;
}
