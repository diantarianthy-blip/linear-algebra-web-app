import streamlit as st
import numpy as np
import plotly.graph_objects as go
from PIL import Image

st.set_page_config(
    page_title="Linear Algebra Interactive App",
    layout="wide"
)

# --- FUNGSI BANTU VISUALISASI VEKTOR ---
def plot_vectors_2d(vectors, title="Visualisasi Vektor 2D"):
    """vectors: list of tuple (name, [x, y], color)"""
    fig = go.Figure()
    max_val = 5.0
    for name, v, color in vectors:
        max_val = max(max_val, abs(v[0]), abs(v[1]))
        fig.add_trace(go.Scatter(
            x=[0, v[0]],
            y=[0, v[1]],
            mode="lines+markers+text",
            name=name,
            line=dict(color=color, width=4),
            marker=dict(size=8),
            text=["", f"{name} ({v[0]:.2f}, {v[1]:.2f})"],
            textposition="top center"
        ))

    limit = max_val + 1.5
    fig.update_layout(
        title=title,
        xaxis=dict(range=[-limit, limit], zeroline=True, zerolinewidth=2, zerolinecolor="gray"),
        yaxis=dict(range=[-limit, limit], zeroline=True, zerolinewidth=2, zerolinecolor="gray", scaleanchor="x", scaleratio=1),
        height=500,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def plot_vectors_3d(vectors, title="Visualisasi Vektor 3D"):
    """vectors: list of tuple (name, [x, y, z], color)"""
    fig = go.Figure()
    for name, v, color in vectors:
        fig.add_trace(go.Scatter3d(
            x=[0, v[0]],
            y=[0, v[1]],
            z=[0, v[2]],
            mode="lines+markers+text",
            name=name,
            line=dict(color=color, width=6),
            marker=dict(size=5),
            text=["", f"{name} ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})"],
            textposition="top center"
        ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube"
        ),
        height=550,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    return fig


# --- FUNGSI BANTU TRANSFORMASI GAMBAR ---
def apply_affine_transform(image: Image.Image, matrix_3x3: np.ndarray) -> Image.Image:
    """
    Menerapkan matriks transformasi homogen 3x3 ke gambar PIL
    menggunakan inverse mapping dengan titik pusat di tengah gambar.
    """
    img_rgb = image.convert("RGBA")
    w, h = img_rgb.size
    cx, cy = w / 2.0, h / 2.0

    # Geser origin ke pusat gambar -> terapkan matriks -> kembalikan ke koordinat piksel
    T_to_center = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
    T_from_center = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)
    full_matrix = T_from_center @ matrix_3x3 @ T_to_center

    try:
        inv_matrix = np.linalg.inv(full_matrix)
    except np.linalg.LinAlgError:
        return img_rgb

    coeffs = (
        inv_matrix[0, 0], inv_matrix[0, 1], inv_matrix[0, 2],
        inv_matrix[1, 0], inv_matrix[1, 1], inv_matrix[1, 2]
    )

    transformed = img_rgb.transform(
        (w, h),
        Image.AFFINE,
        coeffs,
        resample=Image.BICUBIC,
        fillcolor=(240, 242, 246, 255)
    )
    return transformed


# --- NAVIGASI UTAMA ---
st.sidebar.title("Linear Algebra App")
menu = st.sidebar.radio(
    "Pilih Menu Utama:",
    ["Vector Operations & Visualization", "Geometric Transformations"]
)

# ==============================================================================
# MENU 1: VECTOR OPERATIONS AND VISUALIZATION
# ==============================================================================
if menu == "Vector Operations & Visualization":
    st.title("Vector Operations & Visualization")

    operation = st.selectbox(
        "Pilih Operasi Vektor:",
        [
            "Vector Addition (u + v)",
            "Vector Subtraction (u - v)",
            "Scalar Multiplication (k * u)",
            "Dot Product (u · v)",
            "Cross Product (u × v) [3D]",
            "Vector Magnitude (||u||)",
            "Angle Between Two Vectors (θ)",
            "Vector Projection (proj_v u)"
        ]
    )

    # Cross product wajib 3D
    if operation == "Cross Product (u × v) [3D]":
        dim = "3D"
        st.info("Cross product wajib menggunakan vektor 3D.")
    else:
        dim = st.radio("Dimensi Vektor:", ["2D", "3D"], horizontal=True)

    st.subheader("Input Komponen Vektor")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Vektor u**")
        ux = st.number_input("u_x", value=3.0, step=0.5)
        uy = st.number_input("u_y", value=2.0, step=0.5)
        uz = st.number_input("u_z", value=1.0, step=0.5) if dim == "3D" else 0.0
        u = np.array([ux, uy, uz], dtype=float) if dim == "3D" else np.array([ux, uy], dtype=float)

    need_v = operation not in ["Scalar Multiplication (k * u)", "Vector Magnitude (||u||)"]
    with col2:
        if need_v:
            st.markdown("**Vektor v**")
            vx = st.number_input("v_x", value=1.0, step=0.5)
            vy = st.number_input("v_y", value=4.0, step=0.5)
            vz = st.number_input("v_z", value=2.0, step=0.5) if dim == "3D" else 0.0
            v = np.array([vx, vy, vz], dtype=float) if dim == "3D" else np.array([vx, vy], dtype=float)
        elif operation == "Scalar Multiplication (k * u)":
            st.markdown("**Skalar k**")
            k = st.number_input("Nilai skalar (k)", value=2.0, step=0.5)

    st.divider()
    st.subheader("Hasil Perhitungan & Visualisasi")

    vectors_to_plot = [("u", u, "#1f77b4")]

    # 1. Vector Addition
    if operation == "Vector Addition (u + v)":
        res = u + v
        st.latex(r"\mathbf{u} + \mathbf{v} = " + str(np.round(res, 3).tolist()))
        st.write(f"**Langkah:** `{u.tolist()} + {v.tolist()} = {np.round(res, 3).tolist()}`")
        vectors_to_plot.extend([("v", v, "#2ca02c"), ("u + v", res, "#d62728")])

    # 2. Vector Subtraction
    elif operation == "Vector Subtraction (u - v)":
        res = u - v
        st.latex(r"\mathbf{u} - \mathbf{v} = " + str(np.round(res, 3).tolist()))
        st.write(f"**Langkah:** `{u.tolist()} - {v.tolist()} = {np.round(res, 3).tolist()}`")
        vectors_to_plot.extend([("v", v, "#2ca02c"), ("u - v", res, "#d62728")])

    # 3. Scalar Multiplication
    elif operation == "Scalar Multiplication (k * u)":
        res = k * u
        st.latex(r"k \cdot \mathbf{u} = " + str(np.round(res, 3).tolist()))
        st.write(f"**Langkah:** `{k} × {u.tolist()} = {np.round(res, 3).tolist()}`")
        vectors_to_plot.append((f"{k}·u", res, "#d62728"))

    # 4. Dot Product
    elif operation == "Dot Product (u · v)":
        dot_val = float(np.dot(u, v))
        st.latex(r"\mathbf{u} \cdot \mathbf{v} = " + f"{dot_val:.4f}")
        terms = " + ".join([f"({u[i]} × {v[i]})" for i in range(len(u))])
        st.write(f"**Langkah:** `{terms} = {dot_val:.4f}`")
        vectors_to_plot.append(("v", v, "#2ca02c"))

    # 5. Cross Product (3D)
    elif operation == "Cross Product (u × v) [3D]":
        cross_val = np.cross(u, v)
        st.latex(r"\mathbf{u} \times \mathbf{v} = " + str(np.round(cross_val, 3).tolist()))
        st.write(
            f"**Determinan:**\n"
            f"- i: `({u[1]}×{v[2]}) - ({u[2]}×{v[1]}) = {cross_val[0]:.3f}`\n"
            f"- j: `-(({u[0]}×{v[2]}) - ({u[2]}×{v[0]})) = {cross_val[1]:.3f}`\n"
            f"- k: `({u[0]}×{v[1]}) - ({u[1]}×{v[0]}) = {cross_val[2]:.3f}`"
        )
        vectors_to_plot.extend([("v", v, "#2ca02c"), ("u × v", cross_val, "#d62728")])

    # 6. Vector Magnitude
    elif operation == "Vector Magnitude (||u||)":
        mag = float(np.linalg.norm(u))
        st.latex(r"\|\mathbf{u}\| = " + f"{mag:.4f}")
        squares = " + ".join([f"({x})²" for x in u])
        st.write(f"**Langkah:** `√({squares}) = {mag:.4f}`")

    # 7. Angle Between Two Vectors
    elif operation == "Angle Between Two Vectors (θ)":
        norm_u = float(np.linalg.norm(u))
        norm_v = float(np.linalg.norm(v))
        if norm_u == 0 or norm_v == 0:
            st.error("Vektor tidak boleh vektor nol (0) untuk menghitung sudut.")
        else:
            dot_val = float(np.dot(u, v))
            cos_theta = np.clip(dot_val / (norm_u * norm_v), -1.0, 1.0)
            theta_rad = float(np.arccos(cos_theta))
            theta_deg = float(np.degrees(theta_rad))

            st.latex(r"\theta = \arccos\left(\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}\right)")
            st.metric("Sudut (Derajat)", f"{theta_deg:.2f}°")
            st.write(f"**Langkah:**")
            st.write(f"- `u · v = {dot_val:.4f}`")
            st.write(f"- `||u|| = {norm_u:.4f}`, `||v|| = {norm_v:.4f}`")
            st.write(f"- `cos(θ) = {cos_theta:.4f}` → `θ = {theta_rad:.4f} rad = {theta_deg:.2f}°`")
        vectors_to_plot.append(("v", v, "#2ca02c"))

    # 8. Vector Projection
    elif operation == "Vector Projection (proj_v u)":
        norm_v_sq = float(np.dot(v, v))
        if norm_v_sq == 0:
            st.error("Vektor v tidak boleh vektor nol (0) untuk proyeksi.")
        else:
            dot_val = float(np.dot(u, v))
            scalar = dot_val / norm_v_sq
            proj = scalar * v
            st.latex(r"\text{proj}_{\mathbf{v}}\mathbf{u} = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{v}\|^2}\mathbf{v} = " + str(np.round(proj, 3).tolist()))
            st.write(f"**Langkah:** `({dot_val:.4f} / {norm_v_sq:.4f}) × {v.tolist()} = {np.round(proj, 3).tolist()}`")
            vectors_to_plot.extend([("v", v, "#2ca02c"), ("proj_v(u)", proj, "#ff7f0e")])

    # Tampilkan Grafik
    if dim == "2D":
        st.plotly_chart(plot_vectors_2d(vectors_to_plot, title=f"2D: {operation}"), use_container_width=True)
    else:
        st.plotly_chart(plot_vectors_3d(vectors_to_plot, title=f"3D: {operation}"), use_container_width=True)


# ==============================================================================
# MENU 2: GEOMETRIC TRANSFORMATIONS
# ==============================================================================
elif menu == "Geometric Transformations":
    st.title("Geometric Transformations (Matrix-Based)")

    uploaded_file = st.file_uploader("Upload gambar (PNG, JPG, JPEG):", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.info("Silakan upload gambar terlebih dahulu untuk mencoba transformasi geometri.")
    else:
        original_img = Image.open(uploaded_file)

        transform_type = st.selectbox(
            "Pilih Transformasi Geometri:",
            ["Rotation", "Scaling", "Reflection", "Shearing", "Translation"]
        )

        st.subheader("Parameter Transformasi")
        matrix = np.eye(3, dtype=float)
        params_text = ""

        if transform_type == "Rotation":
            angle = st.slider("Sudut Rotasi (derajat)", -180, 180, 45)
            rad = np.radians(angle)
            c, s = np.cos(rad), np.sin(rad)
            # Matriks rotasi pada koordinat layar (y ke bawah)
            matrix = np.array([
                [c, -s, 0],
                [s,  c, 0],
                [0,  0, 1]
            ], dtype=float)
            params_text = f"Sudut θ = {angle}°"

        elif transform_type == "Scaling":
            sx = st.slider("Skala X (Sx)", 0.1, 3.0, 1.5, 0.1)
            sy = st.slider("Skala Y (Sy)", 0.1, 3.0, 1.5, 0.1)
            matrix = np.array([
                [sx, 0,  0],
                [0,  sy, 0],
                [0,  0,  1]
            ], dtype=float)
            params_text = f"Sx = {sx}, Sy = {sy}"

        elif transform_type == "Reflection":
            axis = st.radio("Sumbu Refleksi:", ["Sumbu X (Horizontal flip vertikal)", "Sumbu Y (Vertikal flip horizontal)", "Titik Asal (Origin)"])
            if axis.startswith("Sumbu X"):
                matrix = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
            elif axis.startswith("Sumbu Y"):
                matrix = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
            else:
                matrix = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
            params_text = f"Refleksi terhadap {axis}"

        elif transform_type == "Shearing":
            shx = st.slider("Shear X (Shx)", -1.5, 1.5, 0.5, 0.1)
            shy = st.slider("Shear Y (Shy)", -1.5, 1.5, 0.0, 0.1)
            matrix = np.array([
                [1,   shx, 0],
                [shy, 1,   0],
                [0,   0,   1]
            ], dtype=float)
            params_text = f"Shx = {shx}, Shy = {shy}"

        elif transform_type == "Translation":
            tx = st.slider("Geser X (Tx piksel)", -300, 300, 80, 10)
            ty = st.slider("Geser Y (Ty piksel)", -300, 300, 50, 10)
            matrix = np.array([
                [1, 0, tx],
                [0, 1, ty],
                [0, 0, 1]
            ], dtype=float)
            params_text = f"Tx = {tx} px, Ty = {ty} px"

        transformed_img = apply_affine_transform(original_img, matrix)

        st.divider()
        st.markdown(f"**Parameter aktif:** {params_text}")
        st.markdown("**Matriks Transformasi (Homogen 3×3):**")
        st.latex(
            r"M = \begin{bmatrix}"
            + f"{matrix[0,0]:.3f} & {matrix[0,1]:.3f} & {matrix[0,2]:.1f} \\\\ "
            + f"{matrix[1,0]:.3f} & {matrix[1,1]:.3f} & {matrix[1,2]:.1f} \\\\ "
            + f"{matrix[2,0]:.1f} & {matrix[2,1]:.1f} & {matrix[2,2]:.1f}"
            + r"\end{bmatrix}"
        )

        col_orig, col_trans = st.columns(2)
        with col_orig:
            st.image(original_img, caption="Gambar Asli", use_container_width=True)
        with col_trans:
            st.image(transformed_img, caption=f"Hasil {transform_type}", use_container_width=True)