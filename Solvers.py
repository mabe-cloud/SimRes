import numpy as np

class Solve:
    def __init__(self, n = 6, max_iter=1000):
        self.n = n
        self.max_iter = max_iter

    # Critério de Scarvorought, 1966
    def Scarvorought1966(self):
        self.tol = 0.5*10**(2-self.n)

    # Métodos Diretos
    @staticmethod
    def TDMA(T_matriz, D):
        a = np.diagonal(T_matriz, offset = - 1)
        b = np.diagonal(T_matriz, offset=0)
        c = np.diagonal(T_matriz, offset=+1)
        d = D

        n = len(d)
        c_ = np.zeros(n-1)
        d_ = np.zeros(n)
        x = np.zeros(n)

        # Forward elimination
        c_[0] = c[0] / b[0]
        d_[0] = d[0] / b[0]
        for i in range(1, n-1):
            c_[i] = c[i] / (b[i] - a[i-1] * c_[i-1])
        for i in range(1, n):
            d_[i] = (d[i] - a[i-1] * d_[i-1]) / (b[i] - a[i-1] * c_[i-1])

        # Back substitution
        x[-1] = d_[-1]
        for i in range(n-2, -1, -1):
            x[i] = d_[i] - c_[i] * x[i+1]

        return x

    @staticmethod
    def GaussPiv(A, B):
        A = A.astype(float)
        B = B.astype(float)

        S = np.hstack((A, B.reshape(-1, 1)))

        n = A.shape[0]
        for k in range(n - 1):
            ipr = np.argmax(np.abs(S[k:, k])) + k

            if ipr != k:
                S[[k, ipr], :] = S[[ipr, k], :]

            for i in range(k + 1, n):
                fator_m = S[i, k] / S[k, k]
                S[i, k:] -= fator_m * S[k, k:]

        X = np.zeros(n)
        X[-1] = S[-1, -1] / S[-1, -2]
        for i in range(n - 2, -1, -1):
            X[i] = (S[i, -1] - np.dot(S[i, i + 1:n], X[i + 1:])) / S[i, i]

        return X

    #Métodos Iterativos

    def Gauss_Seidel(self, A, B, x0):
        self.Scarvorought1966()
        x = np.array(x0)
        iter = 0
        n = []
        estimativa = []
        E_pest = []
        Epest = np.linspace(100, 100, len(B))
        v_iter = []

        while np.max(Epest) >= self.tol and iter <= self.max_iter:
            x_old = np.copy(x)

            for i in range(len(B)):
                sum1 = np.dot(A[i, :i], x[:i])
                sum2 = np.dot(A[i, i + 1:], x_old[i + 1:])
                x[i] = (B[i] - sum1 - sum2) / A[i, i]

            Epest = np.abs((x - x_old) / x) * 100

            iter += 1

            v_iter.append(iter)
            estimativa.append(x.copy())
            E_pest.append(Epest)

        return x, v_iter, estimativa, E_pest


    def Gauss_Seidel_rlx(self, A, B, l, x0):
        self.Scarvorought1966()
        x = np.array(x0)
        iter = 0
        n = []
        estimativa = []
        E_pest = []
        Epest = np.linspace(100, 100, len(B))
        v_iter = []

        while np.max(Epest) >= self.tol and iter <= self.max_iter:
            x_old = np.copy(x)

            for i in range(len(B)):
                sum1 = np.dot(A[i, :i], x[:i])
                sum2 = np.dot(A[i, i + 1:], x_old[i + 1:])
                x[i] = (B[i] - sum1 - sum2) / A[i, i]
                x[i] = l * x[i] + (1 - l) * x_old[i]

            Epest = np.abs((x - x_old) / x) * 100

            iter += 1

            v_iter.append(iter)
            estimativa.append(x.copy())
            E_pest.append(Epest)

        return x, v_iter, estimativa, E_pest

    def Newton_Raphson(self, xo, f, df, tol=None, max_iter=None):
        if tol is None:
            self.Scarvorought1966()
            tol = self.tol
        if max_iter is None:
            max_iter = self.max_iter

        Epest = 100.0
        x_old = float(xo)
        erro, roots = [], []
        for _ in range(max_iter):
            fx, dfx = f(x_old), df(x_old)
            if abs(dfx) < 1e-30:
                raise ZeroDivisionError(f"x = {x_old}")
            x_new = x_old - fx / dfx
            Epest = abs((x_new - x_old) / x_new) * 100 if x_new != 0 else abs(x_new - x_old) * 100
            erro.append(Epest)
            roots.append(x_new)
            
            if Epest < tol:
                return x_new, erro
            x_old = x_new
        raise RuntimeError(f"Newton não convergiu em {max_iter} iterações")

    def bisseccao(self, f, a, b, tol=1e-10, max_iter=200):
        fa = f(a)
        fb = f(b)

        if fa * fb > 0:
            raise ValueError(
                f"Bisseção: f(a)={fa:.3e} e f(b)={fb:.3e} têm o mesmo sinal")

        erros = []
        for i in range(max_iter):
            c  = 0.5 * (a + b)
            fc = f(c)

            Epest = abs(b - a) / max(abs(c), 1e-30) * 100.0
            erros.append(Epest)

            if abs(b - a) < tol or abs(fc) < tol:
                return c, erros

            if fa * fc < 0:
                b, fb = c, fc
            else:
                a, fa = c, fc

        raise RuntimeError(f"Bisseção não convergiu em {max_iter} iterações")
