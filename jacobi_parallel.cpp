
// Serial implementation of the Jacobi method for solving the 2D Poisson equation
//
// Compile with:
//     g++ -O3 -march=native -fopt-info-vec jacobi_serial.cpp -o jacobi_serial

#include <iostream>
#include <cmath>
#include <iomanip>
#include <chrono>
#include<stdio.h>
#include <omp.h>

using namespace std;

//using real = double;
using real = float;

template <typename T>
class Matrix {
public:
    Matrix(int rows, int cols) :data_(new T[rows * cols]), rows_(rows), cols_(cols)
    {}


    ~Matrix()
 {
        delete[] data_;
    }

    inline T& operator()(int i, int j) {
        return data_[i * cols_ + j];
    }

    inline const T& operator()(int i, int j) const {
        return data_[i * cols_ + j];
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }

private:
    T* data_;
    int rows_;
    int cols_;
};


int main() {
    // Grid parameters
    int n = 8192;                  // grid points per dimension
    real L = 1.0;                // domain size [0, L] x [0, L]
    real h = L / (n - 1);        // grid spacing
    real tolerance = 1e-6;       // convergence tolerance
    // int maxIterations = 1000;      // maximum iterations - not used in this version

    // Initialize grid
    Matrix<real> u(n, n) ;
    Matrix<real> u_new(n, n) ;
    Matrix<real> f(n, n);

   
            for (int i = 0; i < n ; i++) 
                {
                    for (int j = 0; j < n ; j++) {
                        if (i==0 || i==n-1 ||j==0||i==n-1)
                        {
                            //okraj podminky
                            u(i, j) = 0;
                        }
                        else 
                        {
                            //pocatec podminky
                            u(i, j) = 0;
                            real x = i * h;
                            real y = j * h;
                            f(i, j) = 2 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y);
                        }
                    }
                }

    
    // Jacobi iteration
    real error = tolerance + 1.0;
    int iteration = 0;
    real coeff = h * h / 4.0;

    auto start = chrono::high_resolution_clock::now();
    //Schwartz
    while (iteration < 100) 
    {           
         error = 0.0;
            for(int t = 4; t>2; t--) 
            {
             int overlay = 5; 
                #pragma omp parallel
                    {
                    omp_set_num_threads(t);
                    //while (error > tolerance && iteration < maxIterations) {
                        //#pragma omp for collapse(2)
                            int thread_ID = omp_get_thread_num();
                            if(thread_ID !=0 || thread_ID != t-1)
                            {
                                for (int i = ((thread_ID)/t)-overlay; i < ((thread_ID+1)/t)+overlay; i++)
                                    {
                                        for (int j = ((thread_ID)/t)-overlay; j < ((thread_ID+1)/t)+overlay; j++)
                                        {
                                            u_new(i, j) = coeff * f(i, j) + 0.25 *(u(i+1, j) + u(i-1, j) + u(i, j+1) + u(i, j-1));
                                            //
                                            error = max(error, abs(u_new(i, j) - u(i, j)));
                                        }
                                    } 
                            }
                            if(thread_ID ==0)  
                            {
                                for (int i = ((thread_ID)/t); i < ((thread_ID+1)/t)+overlay; i++)
                                {
                                    for (int j = ((thread_ID)/t); j < ((thread_ID+1)/t)+overlay; j++)
                                    {
                                        u_new(i, j) = coeff * f(i, j) + 0.25 *(u(i+1, j) + u(i-1, j) + u(i, j+1) + u(i, j-1));
                                        //
                                        error = max(error, abs(u_new(i, j) - u(i, j)));
                                    }
                                } 
                            }
                            if(thread_ID == t-1)  
                            {
                                for (int i = ((thread_ID)/t)-overlay; i < ((thread_ID+1)/t); i++)
                                {
                                    for (int j = ((thread_ID)/t)-overlay; j < ((thread_ID+1)/t); j++)
                                    {
                                        u_new(i, j) = coeff * f(i, j) + 0.25 *(u(i+1, j) + u(i-1, j) + u(i, j+1) + u(i, j-1));
                                        //
                                        error = max(error, abs(u_new(i, j) - u(i, j)));
                                    }
                                } 
                            }           
                    }
            }
      // Copy new values to u
            for (int i = 1; i < n - 1; i++) 
            {
                for (int j = 1; j < n - 1; j++) {
                    u(i, j) = u_new(i, j);
                }
            }
        // std::copy(&u(0, 0), &u(n, n), &u_new(n, n));
            iteration++;

            //if (iteration % 100 == 0) {
            //    cout << "Iteration " << iteration << ", Error: "
            //         << scientific << error << endl;
            //}
    }
    auto end = chrono::high_resolution_clock::now();

    cout << "\nConverged in " << iteration << " iterations" << endl;
    cout << "Final Error: " << scientific << error << endl;
    chrono::duration<double> elapsed = end - start;
    cout << "Elapsed time: " << elapsed.count() << " seconds" << endl;

    auto flopsPerSecond = (double)(n - 2) * (n - 2) * 7 * iteration / elapsed.count();
    cout << "Performance: " << fixed << setprecision(2)
         << flopsPerSecond / 1e9 << " GFLOPS" << endl;

    auto memoryPerSecond = (double)(n - 2) * (n - 2) * 9 * sizeof(real) * iteration / elapsed.count();
    cout << "Memory Bandwidth: " << fixed << setprecision(2)
         << memoryPerSecond / (1024 * 1024 * 1024) << " GB/s" << endl;

    return 0;
}
