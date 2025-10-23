from typing import List, Tuple, Dict, Optional
import math


def zeros_matrix(n: int, m: int) -> List[List[float]]:
    return [[0.0 for _ in range(m)] for _ in range(n)]


def zeros_vector(n: int) -> List[float]:
    return [0.0 for _ in range(n)]


def identity_matrix(n: int) -> List[List[float]]:
    I = zeros_matrix(n, n)
    for i in range(n):
        I[i][i] = 1.0
    return I


def transpose(A: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*A)]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    p = len(B)
    m = len(B[0])
    result = zeros_matrix(n, m)
    for i in range(n):
        for k in range(p):
            aik = A[i][k]
            if abs(aik) < 1e-12:
                continue
            for j in range(m):
                result[i][j] += aik * B[k][j]
    return result


def mat_vec_mul(A: List[List[float]], v: List[float]) -> List[float]:
    n = len(A)
    res = [0.0 for _ in range(n)]
    for i in range(n):
        total = 0.0
        row = A[i]
        for j, val in enumerate(row):
            total += val * v[j]
        res[i] = total
    return res


def solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    n = len(A)
    aug = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(aug[i][k]))
        if abs(aug[pivot][k]) < 1e-18:
            raise ValueError("Matriz singular durante la eliminación gaussiana")
        if pivot != k:
            aug[k], aug[pivot] = aug[pivot], aug[k]
        pivot_val = aug[k][k]
        inv_pivot = 1.0 / pivot_val
        for j in range(k, n + 1):
            aug[k][j] *= inv_pivot
        for i in range(n):
            if i == k:
                continue
            factor = aug[i][k]
            if abs(factor) < 1e-18:
                continue
            for j in range(k, n + 1):
                aug[i][j] -= factor * aug[k][j]
    return [aug[i][n] for i in range(n)]


def extract_submatrix(A: List[List[float]], rows: List[int], cols: List[int]) -> List[List[float]]:
    return [[A[i][j] for j in cols] for i in rows]


def extract_subvector(v: List[float], idxs: List[int]) -> List[float]:
    return [v[i] for i in idxs]


def assemble_vector(size: int, values: Dict[int, float]) -> List[float]:
    vec = zeros_vector(size)
    for idx, val in values.items():
        vec[idx] = val
    return vec


class Node:
    __slots__ = ("x", "y", "res", "load")

    def __init__(
        self,
        x: float,
        y: float,
        res: Optional[Tuple[bool, bool, bool]] = None,
        load: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        self.x = x
        self.y = y
        self.res = res if res is not None else (False, False, False)
        self.load = load if load is not None else (0.0, 0.0, 0.0)

    def dof_ids(self, idx: int) -> List[int]:
        base = 3 * idx
        return [base + 0, base + 1, base + 2]


class Frame2D:
    __slots__ = ("ni", "nj", "E", "A", "I")

    def __init__(self, ni: int, nj: int, E: float, A: float, I: float) -> None:
        self.ni = ni
        self.nj = nj
        self.E = E
        self.A = A
        self.I = I

    def length(self, nodes: List[Node]) -> float:
        xi, yi = nodes[self.ni].x, nodes[self.ni].y
        xj, yj = nodes[self.nj].x, nodes[self.nj].y
        return math.hypot(xj - xi, yj - yi)

    def cs(self, nodes: List[Node]) -> Tuple[float, float]:
        xi, yi = nodes[self.ni].x, nodes[self.ni].y
        xj, yj = nodes[self.nj].x, nodes[self.nj].y
        L = self.length(nodes)
        c = (xj - xi) / L
        s = (yj - yi) / L
        return c, s

    def k_local(self, nodes: List[Node]) -> List[List[float]]:
        L = self.length(nodes)
        EA = self.E * self.A
        EI = self.E * self.I
        k = zeros_matrix(6, 6)
        k_ax = EA / L
        k[0][0] += k_ax
        k[0][3] += -k_ax
        k[3][0] += -k_ax
        k[3][3] += k_ax
        k_f = EI / (L ** 3)
        k_add = [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L ** 2, -6.0 * L, 2.0 * L ** 2],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L ** 2, -6.0 * L, 4.0 * L ** 2],
        ]
        idx = [1, 2, 4, 5]
        for a in range(4):
            for b in range(4):
                k[idx[a]][idx[b]] += k_f * k_add[a][b]
        return k

    def T(self, nodes: List[Node]) -> List[List[float]]:
        c, s = self.cs(nodes)
        T = zeros_matrix(6, 6)
        T[0][0] = c
        T[0][1] = s
        T[1][0] = -s
        T[1][1] = c
        T[2][2] = 1.0
        T[3][3] = c
        T[3][4] = s
        T[4][3] = -s
        T[4][4] = c
        T[5][5] = 1.0
        return T

    def k_global(self, nodes: List[Node]) -> List[List[float]]:
        kL = self.k_local(nodes)
        T = self.T(nodes)
        temp = matmul(kL, T)
        return matmul(transpose(T), temp)

    def dof_map(self, nodes: List[Node]) -> List[int]:
        di = nodes[self.ni].dof_ids(self.ni)
        dj = nodes[self.nj].dof_ids(self.nj)
        return di + dj


class Structure2D:
    __slots__ = ("nodes", "elems")

    def __init__(
        self,
        nodes: Optional[List[Node]] = None,
        elems: Optional[List[Frame2D]] = None,
    ) -> None:
        self.nodes = list(nodes) if nodes is not None else []
        self.elems = list(elems) if elems is not None else []

    def assemble_K(self) -> List[List[float]]:
        ndof = 3 * len(self.nodes)
        K = zeros_matrix(ndof, ndof)
        for e in self.elems:
            ke = e.k_global(self.nodes)
            dofs = e.dof_map(self.nodes)
            for a, da in enumerate(dofs):
                for b, db in enumerate(dofs):
                    K[da][db] += ke[a][b]
        return K

    def assemble_R(self) -> List[float]:
        ndof = 3 * len(self.nodes)
        R = zeros_vector(ndof)
        for i, n in enumerate(self.nodes):
            di = n.dof_ids(i)
            R[di[0]] += n.load[0]
            R[di[1]] += n.load[1]
            R[di[2]] += n.load[2]
        return R

    def boundary_masks(self) -> Tuple[List[bool], List[bool]]:
        ndof = 3 * len(self.nodes)
        free = [True] * ndof
        for i, n in enumerate(self.nodes):
            di = n.dof_ids(i)
            for k, fixed in enumerate(n.res):
                if fixed:
                    free[di[k]] = False
        fixed = [not flag for flag in free]
        return free, fixed

    def solve(self):
        K = self.assemble_K()
        R = self.assemble_R()
        free, fixed = self.boundary_masks()
        idx_free = [i for i, flag in enumerate(free) if flag]
        idx_fixed = [i for i, flag in enumerate(fixed) if flag]
        Kff = extract_submatrix(K, idx_free, idx_free)
        Rf = extract_subvector(R, idx_free)
        df = solve_linear_system(Kff, Rf)
        d = zeros_vector(len(R))
        for idx, val in zip(idx_free, df):
            d[idx] = val
        K_fixed = extract_submatrix(K, idx_fixed, list(range(len(R))))
        R_react = mat_vec_mul(K_fixed, d)
        return K, d, free, fixed, R_react

    def element_end_forces_local(self, d: List[float]) -> List[List[float]]:
        forces: List[List[float]] = []
        for e in self.elems:
            dofs = e.dof_map(self.nodes)
            de = [d[i] for i in dofs]
            T = e.T(self.nodes)
            deL = mat_vec_mul(T, de)
            kL = e.k_local(self.nodes)
            fL = mat_vec_mul(kL, deL)
            forces.append(fL)
        return forces


def kgf_cm2_to_pa(value: float) -> float:
    return value * 98_066.5


def tonf_to_newton(value: float) -> float:
    return value * 1000.0 * 9.80665


def crear_portico(tipo: str) -> Tuple[Structure2D, List[Dict[str, str]]]:
    tipo = tipo.lower()
    if tipo not in {"v", "v_invertida"}:
        raise ValueError("Tipo de pórtico no reconocido")

    altura = 3.0  # m
    luz = 4.0  # m

    carga_lateral = tonf_to_newton(5.0)

    nodos = [
        Node(0.0, 0.0, res=(True, True, True)),
        Node(luz, 0.0, res=(True, True, True)),
        Node(0.0, altura),
        Node(luz, altura),
        Node(luz / 2.0, altura, load=(carga_lateral, 0.0, 0.0)),
        Node(luz / 2.0, 0.0, res=(True, True, True)),
    ]

    E_conc = kgf_cm2_to_pa(2_173_705.0)
    E_acero = kgf_cm2_to_pa(20_000_000.0)

    b_col = 0.4
    h_col = 0.4
    A_col = b_col * h_col
    I_col = b_col * h_col ** 3 / 12.0

    b_diag_ext = 0.15
    t_diag = 0.006
    b_diag_int = b_diag_ext - 2.0 * t_diag
    A_diag = b_diag_ext ** 2 - b_diag_int ** 2
    I_diag = (b_diag_ext ** 4 - b_diag_int ** 4) / 12.0

    estructura = Structure2D(nodes=nodos, elems=[])
    etiquetas: List[Dict[str, str]] = []

    def agregar_elemento(ni: int, nj: int, E: float, A: float, I: float, nombre: str, categoria: str):
        estructura.elems.append(Frame2D(ni, nj, E, A, I))
        etiquetas.append({"nombre": nombre, "categoria": categoria})

    agregar_elemento(0, 2, E_conc, A_col, I_col, "Columna izquierda", "columna")
    agregar_elemento(1, 3, E_conc, A_col, I_col, "Columna derecha", "columna")
    agregar_elemento(2, 4, E_conc, A_col, I_col, "Viga izquierda", "viga")
    agregar_elemento(4, 3, E_conc, A_col, I_col, "Viga derecha", "viga")

    if tipo == "v":
        agregar_elemento(2, 5, E_acero, A_diag, I_diag, "Arriostre izquierdo (V)", "arriostre")
        agregar_elemento(3, 5, E_acero, A_diag, I_diag, "Arriostre derecho (V)", "arriostre")
    else:
        agregar_elemento(0, 4, E_acero, A_diag, I_diag, "Arriostre izquierdo (V invertida)", "arriostre")
        agregar_elemento(1, 4, E_acero, A_diag, I_diag, "Arriostre derecho (V invertida)", "arriostre")

    return estructura, etiquetas


def mapear_desplazamientos(estructura: Structure2D, d: List[float]) -> Dict[int, Dict[str, float]]:
    res: Dict[int, Dict[str, float]] = {}
    for idx, nodo in enumerate(estructura.nodes):
        dofs = nodo.dof_ids(idx)
        res[idx] = {
            "ux": d[dofs[0]],
            "uy": d[dofs[1]],
            "rz": d[dofs[2]],
        }
    return res


def mapear_reacciones(estructura: Structure2D, K: List[List[float]], d: List[float]) -> Dict[int, Dict[str, float]]:
    fuerzas_totales = mat_vec_mul(K, d)
    cargas = estructura.assemble_R()
    reacciones = [ft - c for ft, c in zip(fuerzas_totales, cargas)]
    res: Dict[int, Dict[str, float]] = {}
    for idx, nodo in enumerate(estructura.nodes):
        dofs = nodo.dof_ids(idx)
        res[idx] = {
            "ux": reacciones[dofs[0]],
            "uy": reacciones[dofs[1]],
            "rz": reacciones[dofs[2]],
        }
    return res


def analizar_portico(tipo: str) -> Dict[str, object]:
    estructura, etiquetas = crear_portico(tipo)
    K, d, free, fixed, _ = estructura.solve()
    desplazamientos = mapear_desplazamientos(estructura, d)
    reacciones = mapear_reacciones(estructura, K, d)
    esfuerzos_locales = estructura.element_end_forces_local(d)
    resumen_elementos = []
    for meta, elem, f in zip(etiquetas, estructura.elems, esfuerzos_locales):
        resumen_elementos.append({
            "nombre": meta["nombre"],
            "categoria": meta["categoria"],
            "nodos": (elem.ni, elem.nj),
            "f_local": f,
        })

    return {
        "estructura": estructura,
        "desplazamientos": desplazamientos,
        "reacciones": reacciones,
        "elementos": resumen_elementos,
        "matriz_K": K,
        "vector_d": d,
        "etiquetas": etiquetas,
        "tipo": tipo,
    }


def imprimir_comparativa(resultados: Dict[str, Dict[str, object]]) -> None:
    casos = list(resultados.keys())
    nodos_interes = {
        2: "Nodo 2 (esquina superior izquierda)",
        3: "Nodo 3 (esquina superior derecha)",
        4: "Nodo 4 (centro de viga superior)",
    }

    print("== Desplazamientos laterales (mm) ==")
    for idx, descripcion in nodos_interes.items():
        valores = []
        for nombre in casos:
            ux = resultados[nombre]["desplazamientos"][idx]["ux"] * 1000.0
            valores.append((nombre, ux))
        print(f"{descripcion}:")
        for nombre, ux in valores:
            print(f"  {nombre:>12}: {ux:10.4f} mm")
    print()

    print("== Desplazamientos verticales (mm) ==")
    for idx, descripcion in nodos_interes.items():
        valores = []
        for nombre in casos:
            uy = resultados[nombre]["desplazamientos"][idx]["uy"] * 1000.0
            valores.append((nombre, uy))
        print(f"{descripcion}:")
        for nombre, uy in valores:
            print(f"  {nombre:>12}: {uy:10.4f} mm")
    print()

    print("== Fuerzas axiales en arriostres (kN) ==")
    for nombre in casos:
        print(f"Caso {nombre}:")
        for elem in resultados[nombre]["elementos"]:
            if elem["categoria"] == "arriostre":
                axial_i = elem["f_local"][0] / 1000.0
                axial_j = -elem["f_local"][3] / 1000.0
                print(
                    f"  {elem['nombre']}: N_i = {axial_i:9.3f} kN, N_j = {axial_j:9.3f} kN"
                )
    print()

    print("== Cortantes en la base (kN) ==")
    for nombre in casos:
        reacciones = resultados[nombre]["reacciones"]
        cortante_base = (
            reacciones[0]["ux"]
            + reacciones[1]["ux"]
            + reacciones[5]["ux"]
        ) / 1000.0
        print(f"  {nombre:>12}: {cortante_base:10.3f} kN")


def main() -> None:
    resultados: Dict[str, Dict[str, object]] = {
        "V": analizar_portico("v"),
        "V invertida": analizar_portico("v_invertida"),
    }

    imprimir_comparativa(resultados)


if __name__ == "__main__":
    main()
