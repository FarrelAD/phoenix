"""
Blender 5.x headless 3D Phoenix Rig Builder & Cel-Shader Renderer.

Constructs a true 3D, articulated, multi-collection Phoenix scene with:
- 01_Head_Crest: Sculpted 3D raptor head, hooked beak, heavy overhanging angry
  brow shield, slit eye, cream-gold cheek spikes, and S-curved 3D flame crest.
- 02_Body_Neck: True S-curved 3D avian neck, proud puffed chest, shingled 3D
  plumage blades, and tucked 3D raptor talons.
- 03_Near_Wing & 04_Far_Wing: Articulated 3D wings tucked cleanly into the
  shoulders with 3 overlapping tiers of curved primary, secondary, and covert feathers.
- 05_Tail_Plumes: Flowing 3D S-curved phoenix tail ribbons attached at the rump.
- 06_Flame_Aura & 07_Embers: 3D swirling foreground/background fire ribbons and embers.

Saves `scene/phoenix.blend` (editable in Blender GUI) and `scene/phoenix.glb`,
applies camera/pose/layer/style settings from JSON args, and renders a clean
cel-shaded EEVEE frame for CSV quantization.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector


def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r = srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


THEMES: dict[str, dict[str, list[str]]] = {
    "obsidian_fire": {
        "bg": ["#0d1117"],
        "outline": ["#180a10"],
        "fire_warm": ["#440e18", "#84161c", "#c4261c", "#ea580c", "#f59e0b"],
        "fire_hot": ["#84161c", "#c4261c", "#ea580c", "#f59e0b", "#fde047"],
        "cream_face": ["#c4261c", "#ea580c", "#f59e0b", "#fde047", "#fef3c7"],
        "gold_beak": ["#84161c", "#c4261c", "#ea580c", "#f59e0b", "#fde047"],
        "deep_wing": ["#180a10", "#440e18", "#84161c", "#c4261c", "#ea580c"],
    },
    "solar_gold": {
        "bg": ["#0d1117"],
        "outline": ["#180a10"],
        "fire_warm": ["#84161c", "#c4261c", "#ea580c", "#f59e0b", "#fde047", "#fef3c7"],
        "fire_hot": ["#c4261c", "#ea580c", "#f59e0b", "#fde047", "#fef3c7", "#fffbeb"],
        "cream_face": [
            "#ea580c",
            "#f59e0b",
            "#fde047",
            "#fef3c7",
            "#fffbeb",
            "#fffbeb",
        ],
        "gold_beak": ["#c4261c", "#f59e0b", "#fde047", "#fef3c7", "#fffbeb"],
        "deep_wing": ["#440e18", "#84161c", "#c4261c", "#ea580c", "#f59e0b"],
    },
    "crimson_eclipse": {
        "bg": ["#0d1117"],
        "outline": ["#180a10"],
        "fire_warm": ["#180a10", "#440e18", "#84161c", "#c4261c", "#ea580c", "#f59e0b"],
        "fire_hot": ["#440e18", "#84161c", "#c4261c", "#ea580c", "#f59e0b", "#fde047"],
        "cream_face": [
            "#84161c",
            "#c4261c",
            "#ea580c",
            "#f59e0b",
            "#fde047",
            "#fef3c7",
        ],
        "gold_beak": ["#440e18", "#c4261c", "#ea580c", "#f59e0b", "#fde047"],
        "deep_wing": ["#180a10", "#1d141e", "#440e18", "#84161c", "#c4261c"],
    },
}


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def make_emission_mat(name: str, hex_color: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    assert tree is not None
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emi = tree.nodes.new("ShaderNodeEmission")
    emi.inputs["Color"].default_value = hex_rgba(hex_color)
    emi.inputs["Strength"].default_value = 1.0
    tree.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_outline_mat(hex_color: str) -> bpy.types.Material:
    mat = make_emission_mat("Mat_Outline", hex_color)
    mat.use_backface_culling = True
    return mat


def make_cel_mat(
    name: str, ramp_hexes: list[str], bias: float = 0.08, tip_gradient: float = 0.0
) -> bpy.types.Material:
    """Build an EEVEE ShaderToRGB cel material with optional 3D tip-fire gradient."""
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    assert tree is not None
    tree.nodes.clear()

    out = tree.nodes.new("ShaderNodeOutputMaterial")
    diff = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    s2rgb = tree.nodes.new("ShaderNodeShaderToRGB")
    bw = tree.nodes.new("ShaderNodeRGBToBW")

    math_add = tree.nodes.new("ShaderNodeMath")
    math_add.operation = "ADD"
    math_add.use_clamp = True
    math_add.inputs[1].default_value = bias

    tree.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
    tree.links.new(s2rgb.outputs["Color"], bw.inputs["Color"])
    tree.links.new(bw.outputs["Val"], math_add.inputs[0])
    fac_socket = math_add.outputs["Value"]

    if tip_gradient > 0.0:
        # Blend local Generated X so 3D feathers/flames blaze hotter toward tips
        tex_coord = tree.nodes.new("ShaderNodeTexCoord")
        sep_xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
        grad_x = tree.nodes.new("ShaderNodeMath")
        grad_x.operation = "MULTIPLY"
        grad_x.inputs[1].default_value = tip_gradient

        mix_add = tree.nodes.new("ShaderNodeMath")
        mix_add.operation = "ADD"
        mix_add.use_clamp = True

        tree.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])
        tree.links.new(sep_xyz.outputs["X"], grad_x.inputs[0])
        tree.links.new(fac_socket, mix_add.inputs[0])
        tree.links.new(grad_x.outputs["Value"], mix_add.inputs[1])
        fac_socket = mix_add.outputs["Value"]

    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    elements = ramp.color_ramp.elements
    while len(elements) > 1:
        elements.remove(elements[-1])

    n = len(ramp_hexes)
    for i, hx in enumerate(ramp_hexes):
        pos = 0.10 + (i / max(1, n - 1)) * 0.72 if n > 1 else 0.0
        el = elements[0] if i == 0 else elements.new(pos)
        el.position = pos
        el.color = hex_rgba(hx)

    emi = tree.nodes.new("ShaderNodeEmission")
    emi.inputs["Strength"].default_value = 1.0

    tree.links.new(fac_socket, ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], emi.inputs["Color"])
    tree.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_pivot(
    name: str, loc: tuple[float, float, float], col: bpy.types.Collection, parent=None
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = 0.35
    empty.location = Vector(loc)
    col.objects.link(empty)
    if parent is not None:
        empty.parent = parent
    return empty


def add_inverted_hull_outline(
    obj: bpy.types.Object, outline_mat: bpy.types.Material, thickness: float
) -> None:
    if thickness <= 0.0:
        return
    obj.data.materials.append(outline_mat)
    outline_idx = len(obj.data.materials) - 1
    sol = obj.modifiers.new(name="CelOutline", type="SOLIDIFY")
    sol.thickness = -thickness
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.material_offset = outline_idx


def create_lofted_tube_mesh(
    name: str,
    stations: list[tuple[tuple[float, float, float], float, float]],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    outline_mat: bpy.types.Material | None = None,
    outline_thickness: float = 0.02,
    ring_verts: int = 14,
    subsurf_levels: int = 2,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a smooth sculpted 3D organic lofted mesh along 3D spine stations."""
    bm = bmesh.new()
    rings = []

    for idx, (pos, ry, rz) in enumerate(stations):
        center = Vector(pos)
        if idx < len(stations) - 1:
            tangent = (Vector(stations[idx + 1][0]) - center).normalized()
        else:
            tangent = (center - Vector(stations[idx - 1][0])).normalized()

        up_ref = Vector((0.0, 1.0, 0.0))
        if abs(tangent.dot(up_ref)) > 0.92:
            up_ref = Vector((0.0, 0.0, 1.0))
        perp1 = tangent.cross(up_ref).normalized()
        perp2 = perp1.cross(tangent).normalized()

        ring = []
        for k in range(ring_verts):
            ang = 2.0 * math.pi * k / ring_verts
            ca, sa = math.cos(ang), math.sin(ang)
            v_pos = center + perp2 * (ca * ry) + perp1 * (sa * rz)
            ring.append(bm.verts.new(v_pos))
        rings.append(ring)

    for r_i in range(len(rings) - 1):
        r0, r1 = rings[r_i], rings[r_i + 1]
        for k in range(ring_verts):
            kn = (k + 1) % ring_verts
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    c_start = bm.verts.new(Vector(stations[0][0]))
    for k in range(ring_verts):
        bm.faces.new((rings[0][(k + 1) % ring_verts], rings[0][k], c_start))
    c_end = bm.verts.new(Vector(stations[-1][0]))
    for k in range(ring_verts):
        bm.faces.new((rings[-1][k], rings[-1][(k + 1) % ring_verts], c_end))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent is not None:
        obj.parent = parent

    if subsurf_levels > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subsurf_levels
        sub.render_levels = subsurf_levels

    if outline_mat is not None:
        add_inverted_hull_outline(obj, outline_mat, outline_thickness)

    return obj


def create_3d_feather_blade(
    name: str,
    pts: list[tuple[float, float, float]],
    widths: list[float],
    thickness: float,
    twist_rad: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    outline_mat: bpy.types.Material | None = None,
    outline_thickness: float = 0.016,
    parent: bpy.types.Object | None = None,
    up_hint: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> bpy.types.Object:
    """Create a sculpted 3D curved feather/flame blade with diamond cross-section."""
    dense_pts: list[Vector] = []
    dense_w: list[float] = []
    v_pts = [Vector(p) for p in pts]
    n_seg = len(v_pts) - 1
    sub_steps = 6

    for i in range(n_seg):
        p0 = v_pts[max(0, i - 1)]
        p1 = v_pts[i]
        p2 = v_pts[i + 1]
        p3 = v_pts[min(n_seg, i + 2)]
        w1, w2 = widths[i], widths[i + 1]
        steps_here = sub_steps if i < n_seg - 1 else sub_steps + 1
        for s in range(steps_here):
            t = s / sub_steps
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            dense_pts.append(pos)
            dense_w.append(w1 * (1.0 - t) + w2 * t)

    bm = bmesh.new()
    rings = []
    up_vec = Vector(up_hint).normalized()

    for idx, (pos, w) in enumerate(zip(dense_pts, dense_w, strict=True)):
        frac = idx / max(1, len(dense_pts) - 1)
        if idx < len(dense_pts) - 1:
            tang = (dense_pts[idx + 1] - pos).normalized()
        else:
            tang = (pos - dense_pts[idx - 1]).normalized()

        ref = up_vec
        if abs(tang.dot(ref)) > 0.94:
            ref = Vector((0.0, 0.0, 1.0))
        blade_dir = tang.cross(ref).normalized()
        norm_dir = blade_dir.cross(tang).normalized()

        ang = twist_rad * frac
        ca, sa = math.cos(ang), math.sin(ang)
        b_rot = blade_dir * ca + norm_dir * sa
        n_rot = -blade_dir * sa + norm_dir * ca

        th = thickness * (1.0 - 0.72 * frac)
        v0 = bm.verts.new(pos + b_rot * w)
        v1 = bm.verts.new(pos + n_rot * th)
        v2 = bm.verts.new(pos - b_rot * (w * 0.85))
        v3 = bm.verts.new(pos - n_rot * th)
        rings.append((v0, v1, v2, v3))

    for r_i in range(len(rings) - 1):
        r0, r1 = rings[r_i], rings[r_i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    c0 = bm.verts.new(dense_pts[0])
    for k in range(4):
        bm.faces.new((rings[0][(k + 1) % 4], rings[0][k], c0))
    c1 = bm.verts.new(dense_pts[-1])
    for k in range(4):
        bm.faces.new((rings[-1][k], rings[-1][(k + 1) % 4], c1))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent is not None:
        obj.parent = parent

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    if outline_mat is not None and outline_thickness > 0:
        add_inverted_hull_outline(obj, outline_mat, outline_thickness)

    return obj


def build_phoenix_rig(
    theme_name: str, outline_thickness: float
) -> dict[str, bpy.types.Object]:
    theme = THEMES.get(theme_name, THEMES["obsidian_fire"])
    mat_outline = make_outline_mat(theme["outline"][0])
    mat_fire_warm = make_cel_mat(
        "Mat_FireWarm", theme["fire_warm"], bias=0.0, tip_gradient=0.38
    )
    mat_fire_hot = make_cel_mat(
        "Mat_FireHot", theme["fire_hot"], bias=0.04, tip_gradient=0.42
    )
    mat_cream_face = make_cel_mat("Mat_CreamFace", theme["cream_face"], bias=0.18)
    mat_gold_beak = make_cel_mat("Mat_GoldBeak", theme["gold_beak"], bias=0.12)
    mat_deep_wing = make_cel_mat(
        "Mat_DeepWing", theme["deep_wing"], bias=0.0, tip_gradient=0.25
    )
    mat_eye_iris = make_emission_mat("Mat_EyeIris", "#c4261c")
    mat_eye_glint = make_emission_mat("Mat_EyeGlint", "#fffbeb")
    mat_dark_seam = make_emission_mat("Mat_DarkSeam", "#180a10")

    col_rig = get_or_create_collection("00_Rig_Pivots")
    col_head = get_or_create_collection("01_Head_Crest")
    col_body = get_or_create_collection("02_Body_Neck")
    col_near_wing = get_or_create_collection("03_Near_Wing")
    col_far_wing = get_or_create_collection("04_Far_Wing")
    col_tail = get_or_create_collection("05_Tail_Plumes")
    col_aura = get_or_create_collection("06_Flame_Aura")
    col_embers = get_or_create_collection("07_Embers")

    root_pivot = make_pivot("Phoenix_Root", (0.0, 0.0, 0.0), col_rig)
    body_pivot = make_pivot("Body_Pivot", (0.0, 0.0, 0.0), col_rig, root_pivot)
    head_pivot = make_pivot("Head_Pivot", (-0.42, 0.0, 1.48), col_rig, body_pivot)
    # Wing pivots tucked deeply inside the upper back/shoulders so zero seam shows!
    near_wing_pivot = make_pivot(
        "Near_Wing_Pivot", (0.22, -0.18, 0.62), col_rig, body_pivot
    )
    far_wing_pivot = make_pivot(
        "Far_Wing_Pivot", (0.25, 0.20, 0.68), col_rig, body_pivot
    )
    tail_pivot = make_pivot("Tail_Pivot", (1.42, 0.0, -0.35), col_rig, body_pivot)

    # -----------------------------------------------------------------------
    # 02_Body_Neck: True proud S-curved avian neck & puffed chest!
    # -----------------------------------------------------------------------
    body_stations = [
        ((-0.42, 0.0, 1.52), 0.24, 0.24),  # Skull base
        ((-0.10, 0.0, 1.15), 0.28, 0.28),  # Graceful S-curve arching BACK at nape!
        ((-0.26, 0.0, 0.64), 0.42, 0.44),  # Swelling FORWARD into proud muscular chest!
        ((-0.12, 0.0, 0.16), 0.52, 0.50),  # Full heroic breast
        ((0.38, 0.0, -0.15), 0.44, 0.42),  # Mid torso sweeping back
        ((0.95, 0.0, -0.28), 0.30, 0.28),  # Lower torso
        ((1.48, 0.0, -0.36), 0.14, 0.14),  # Rump / tail base
    ]
    create_lofted_tube_mesh(
        "Phoenix_TorsoNeck",
        body_stations,
        col_body,
        mat_fire_warm,
        mat_outline,
        outline_thickness,
        parent=body_pivot,
    )

    # Swept fiery neck & chest plumage blades hugging the S-curve
    mane_blades = [
        # Back-of-neck fiery mane feathers flaring backward (+X)
        (
            [(-0.18, -0.14, 1.32), (0.18, -0.18, 1.18), (0.46, -0.16, 1.08)],
            [0.15, 0.14, 0.02],
            mat_fire_hot,
        ),
        (
            [(-0.08, -0.16, 1.08), (0.28, -0.20, 0.92), (0.58, -0.18, 0.80)],
            [0.17, 0.15, 0.02],
            mat_fire_hot,
        ),
        (
            ([-0.12, -0.20, 0.84], [0.24, -0.26, 0.66], [0.54, -0.22, 0.52]),
            [0.18, 0.16, 0.02],
            mat_fire_warm,
        ),
        # Proud front chest flame-scales curving down-back along the breast contour
        (
            [(-0.34, -0.22, 0.82), (-0.46, -0.28, 0.54), (-0.36, -0.26, 0.26)],
            [0.18, 0.16, 0.025],
            mat_fire_hot,
        ),
        (
            [(-0.22, -0.36, 0.68), (-0.30, -0.44, 0.38), (-0.16, -0.40, 0.10)],
            [0.22, 0.18, 0.025],
            mat_fire_hot,
        ),
        (
            [(-0.32, -0.26, 0.42), (-0.38, -0.34, 0.12), (-0.20, -0.30, -0.16)],
            [0.22, 0.18, 0.025],
            mat_fire_warm,
        ),
    ]
    for idx, (pts, wds, m_use) in enumerate(mane_blades):
        create_3d_feather_blade(
            f"NeckChestPlume_{idx:02d}",
            [tuple(p) for p in pts],
            wds,
            0.04,
            0.12,
            col_body,
            m_use,
            mat_outline,
            outline_thickness * 0.75,
            parent=body_pivot,
            up_hint=(0.0, 1.0, 0.0),
        )

    # Tucked 3D raptor legs & talons (visible in full soaring view)
    for side_idx, y_off in enumerate((-0.20, 0.20)):
        thigh_pts = [
            ((0.38, y_off, -0.22), 0.15, 0.15),
            ((0.55, y_off, -0.52), 0.09, 0.09),
            ((0.50, y_off, -0.68), 0.05, 0.05),
        ]
        create_lofted_tube_mesh(
            f"Leg_{side_idx}",
            thigh_pts,
            col_body,
            mat_fire_warm,
            mat_outline,
            outline_thickness * 0.75,
            parent=body_pivot,
        )
        for t_i, y_sp in enumerate((-0.04, 0.0, 0.04)):
            create_3d_feather_blade(
                f"Talon_{side_idx}_{t_i}",
                [
                    (0.50, y_off + y_sp, -0.68),
                    (0.36, y_off + y_sp, -0.78),
                    (0.40, y_off + y_sp, -0.88),
                ],
                [0.04, 0.03, 0.008],
                0.025,
                0.0,
                col_body,
                mat_gold_beak,
                mat_outline,
                outline_thickness * 0.6,
                parent=body_pivot,
            )

    # -----------------------------------------------------------------------
    # 01_Head_Crest: Sleek Aerodynamic Eagle-Phoenix Head, Hooked Beak, Fierce Slit Eye
    # -----------------------------------------------------------------------
    skull_stations = [
        ((0.28, 0.0, -0.04), 0.24, 0.23),  # Back of cranium
        ((0.02, 0.0, 0.05), 0.26, 0.24),  # Crown
        ((-0.24, 0.0, 0.01), 0.20, 0.18),  # Forehead
        ((-0.44, 0.0, -0.05), 0.13, 0.13),  # Snout / cere bridge
    ]
    create_lofted_tube_mesh(
        "Head_Cranium",
        skull_stations,
        col_head,
        mat_cream_face,
        mat_outline,
        outline_thickness * 0.9,
        parent=head_pivot,
    )

    # Compact, Muscular, Razor-Hooked Closed Golden Eagle Beak!
    upper_beak_stations = [
        ((-0.30, 0.0, -0.01), 0.15, 0.15),  # Thick raptor cere base
        ((-0.48, 0.0, -0.03), 0.11, 0.12),  # High arched golden culmen
        ((-0.62, 0.0, -0.11), 0.065, 0.08),  # Steep eagle curve
        ((-0.68, 0.0, -0.25), 0.026, 0.03),  # Wicked downward hook
        ((-0.66, 0.0, -0.33), 0.006, 0.008),  # Needle point
    ]
    create_lofted_tube_mesh(
        "Beak_Upper",
        upper_beak_stations,
        col_head,
        mat_gold_beak,
        mat_outline,
        outline_thickness * 0.9,
        parent=head_pivot,
    )
    lower_beak_stations = [
        ((-0.28, 0.0, -0.11), 0.11, 0.075),
        ((-0.46, 0.0, -0.12), 0.08, 0.055),
        ((-0.58, 0.0, -0.16), 0.02, 0.02),
    ]
    create_lofted_tube_mesh(
        "Beak_Lower",
        lower_beak_stations,
        col_head,
        mat_gold_beak,
        mat_outline,
        outline_thickness * 0.8,
        parent=head_pivot,
    )

    for y_sign in (-1.0, 1.0):
        # Crisp dark beak mouth seam
        create_3d_feather_blade(
            f"MouthSeam_{int(y_sign)}",
            [
                (-0.28, 0.11 * y_sign, -0.095),
                (-0.46, 0.085 * y_sign, -0.105),
                (-0.60, 0.04 * y_sign, -0.15),
            ],
            [0.024, 0.018, 0.006],
            0.02,
            0.0,
            col_head,
            mat_dark_seam,
            None,
            0.0,
            parent=head_pivot,
        )

        # Bold dark obsidian eye-socket recess + Crimson Iris + Searing White-Hot Glint!
        for part_name, loc, scale_v, rot_y, m_eye in [
            (
                f"EyeSocket_{int(y_sign)}",
                (-0.19, 0.192 * y_sign, 0.002),
                (0.155, 0.05, 0.075),
                -18.0,
                mat_dark_seam,
            ),
            (
                f"EyeIris_{int(y_sign)}",
                (-0.19, 0.215 * y_sign, 0.002),
                (0.095, 0.04, 0.046),
                -18.0,
                mat_eye_iris,
            ),
            (
                f"EyeGlint_{int(y_sign)}",
                (-0.215, 0.235 * y_sign, 0.010),
                (0.042, 0.03, 0.030),
                -18.0,
                mat_eye_glint,
            ),
        ]:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=14, ring_count=10, radius=1.0, location=loc
            )
            sp = bpy.context.active_object
            assert sp is not None
            sp.name = part_name
            sp.scale = Vector(scale_v)
            sp.rotation_euler = Euler((0.0, math.radians(rot_y), 0.0), "XYZ")
            sp.data.materials.append(m_eye)
            for col_old in list(sp.users_collection):
                col_old.objects.unlink(sp)
            col_head.objects.link(sp)
            sp.parent = head_pivot

        # Heavy overhanging angry supraorbital brow shield for a predatory scowl
        create_3d_feather_blade(
            f"AngryBrow_{int(y_sign)}",
            [
                (-0.36, 0.15 * y_sign, -0.02),
                (-0.16, 0.235 * y_sign, 0.055),
                (0.18, 0.25 * y_sign, 0.18),
                (0.46, 0.24 * y_sign, 0.28),
            ],
            [0.06, 0.11, 0.09, 0.015],
            0.055,
            0.15 * y_sign,
            col_head,
            mat_cream_face,
            mat_outline,
            outline_thickness * 0.85,
            parent=head_pivot,
            up_hint=(0.0, y_sign, 0.25),
        )

        # Swept-back Luminous Cream-Gold 3D Cheek Ruff Spikes
        cheek_spikes = [
            (
                [
                    (-0.16, 0.19 * y_sign, -0.04),
                    (0.14, 0.28 * y_sign, 0.03),
                    (0.48, 0.30 * y_sign, 0.14),
                ],
                [0.10, 0.12, 0.015],
            ),
            (
                [
                    (-0.22, 0.17 * y_sign, -0.10),
                    (0.08, 0.26 * y_sign, -0.06),
                    (0.42, 0.28 * y_sign, 0.00),
                ],
                [0.09, 0.11, 0.015],
            ),
            (
                [
                    (-0.14, 0.15 * y_sign, -0.15),
                    (0.12, 0.22 * y_sign, -0.15),
                    (0.36, 0.24 * y_sign, -0.11),
                ],
                [0.08, 0.09, 0.015],
            ),
        ]
        for c_i, (c_pts, c_w) in enumerate(cheek_spikes):
            create_3d_feather_blade(
                f"CheekSpike_{int(y_sign)}_{c_i}",
                c_pts,
                c_w,
                0.035,
                0.12 * y_sign,
                col_head,
                mat_cream_face,
                mat_outline,
                outline_thickness * 0.75,
                parent=head_pivot,
                up_hint=(0.0, y_sign, 0.2),
            )

    # Flowing S-Curved 3D Flame Crest Plumes streaming back & curling gracefully up!
    crest_defs = [
        (
            [
                (-0.20, 0.0, 0.14),
                (0.16, 0.0, 0.38),
                (0.64, 0.0, 0.44),
                (0.88, 0.0, 0.74),
                (0.72, 0.0, 0.90),
            ],
            [0.12, 0.16, 0.12, 0.07, 0.012],
            mat_fire_hot,
        ),
        (
            [
                (-0.04, -0.06, 0.16),
                (0.38, -0.08, 0.32),
                (0.90, -0.10, 0.34),
                (1.18, -0.08, 0.62),
                (1.06, -0.06, 0.78),
            ],
            [0.13, 0.15, 0.11, 0.06, 0.012],
            mat_fire_hot,
        ),
        (
            [
                (0.08, 0.05, 0.12),
                (0.52, 0.06, 0.20),
                (1.02, 0.08, 0.16),
                (1.26, 0.06, 0.34),
            ],
            [0.12, 0.13, 0.08, 0.012],
            mat_fire_warm,
        ),
        (
            [
                (-0.28, -0.03, 0.10),
                (-0.04, -0.04, 0.28),
                (0.22, -0.04, 0.46),
                (0.16, -0.04, 0.60),
            ],
            [0.09, 0.09, 0.05, 0.012],
            mat_cream_face,
        ),
    ]
    for idx, (pts, wds, m_cr) in enumerate(crest_defs):
        create_3d_feather_blade(
            f"CrestPlume_{idx:02d}",
            pts,
            wds,
            0.04,
            0.08,
            col_head,
            m_cr,
            mat_outline,
            outline_thickness * 0.8,
            parent=head_pivot,
            up_hint=(0.0, 1.0, 0.0),
        )

    # -----------------------------------------------------------------------
    # 03_Near_Wing & 04_Far_Wing: Sculpted Arched 3D Wings Tucked Into Torso
    # -----------------------------------------------------------------------
    def populate_wing(
        prefix: str,
        col_w: bpy.types.Collection,
        piv: bpy.types.Object,
        y_dir: float,
        is_far: bool,
    ) -> None:
        m_primary = mat_deep_wing if is_far else mat_fire_warm
        m_leading = mat_fire_warm if is_far else mat_fire_hot

        # Organic S-arched 3D leading-edge wing arm
        arm_stations = [
            ((-0.05, -0.05 * y_dir, -0.15), 0.14, 0.15),
            ((0.18, 0.16 * y_dir, 0.52), 0.17, 0.18),
            ((0.46, 0.34 * y_dir, 1.32), 0.15, 0.16),
            ((1.18, 0.48 * y_dir, 1.98), 0.10, 0.11),
            ((2.15, 0.58 * y_dir, 2.45), 0.03, 0.035),
        ]
        create_lofted_tube_mesh(
            f"{prefix}_Arm",
            arm_stations,
            col_w,
            m_leading,
            mat_outline,
            outline_thickness * 0.9,
            parent=piv,
        )

        # 10 sweeping 3D primary & secondary flight feathers fanning to wingtip
        for f_i in range(10):
            u = f_i / 9.0
            bx = 0.08 + u * 1.55
            by = (0.08 + u * 0.42) * y_dir
            bz = 0.08 + u * 1.82
            span = 1.45 + u * 1.15
            angle_z = -0.16 + u * 0.44
            tip_x = bx + span * math.cos(angle_z)
            tip_z = bz + span * math.sin(angle_z)
            tip_y = by + (0.16 + 0.12 * u) * y_dir
            mid_x = (bx + tip_x) * 0.5 - 0.10
            mid_z = (bz + tip_z) * 0.5 + 0.14
            mid_y = (by + tip_y) * 0.5 + 0.06 * y_dir

            create_3d_feather_blade(
                f"{prefix}_Primary_{f_i:02d}",
                [(bx, by, bz), (mid_x, mid_y, mid_z), (tip_x, tip_y, tip_z)],
                [0.19, 0.22, 0.018],
                0.038,
                0.18 * y_dir,
                col_w,
                m_leading if f_i >= 7 else m_primary,
                mat_outline,
                outline_thickness * 0.8,
                parent=piv,
                up_hint=(0.0, y_dir, 0.2),
            )

        # 7 overlapping upper covert feathers shrouding the wing arm seamlessly!
        for c_i in range(7):
            u = c_i / 6.0
            bx = 0.02 + u * 1.05
            by = (0.12 + u * 0.36) * y_dir
            bz = 0.02 + u * 1.35
            create_3d_feather_blade(
                f"{prefix}_Covert_{c_i:02d}",
                [
                    (bx, by, bz),
                    (bx + 0.58, by + 0.10 * y_dir, bz + 0.10),
                    (bx + 1.12, by + 0.14 * y_dir, bz + 0.14),
                ],
                [0.18, 0.20, 0.02],
                0.04,
                0.15 * y_dir,
                col_w,
                mat_deep_wing if is_far else mat_fire_warm,
                mat_outline,
                outline_thickness * 0.75,
                parent=piv,
                up_hint=(0.0, y_dir, 0.25),
            )

    populate_wing("NearWing", col_near_wing, near_wing_pivot, y_dir=-1.0, is_far=False)
    populate_wing("FarWing", col_far_wing, far_wing_pivot, y_dir=1.0, is_far=True)
    # Angle FarWing forward-left & lower for clean 3D depth framing
    far_wing_pivot.rotation_euler = Euler(
        (math.radians(-18), math.radians(22), math.radians(-28)), "XYZ"
    )

    # -----------------------------------------------------------------------
    # 05_Tail_Plumes: 4 Flowing 3D S-Curved Tail Ribbons Attached at Rump
    # -----------------------------------------------------------------------
    tail_defs = [
        (
            [
                (0.0, -0.06, 0.06),
                (0.85, -0.18, -0.12),
                (1.85, -0.12, 0.38),
                (2.75, -0.08, 0.62),
                (2.95, -0.06, 0.38),
            ],
            [0.20, 0.17, 0.14, 0.10, 0.015],
            mat_fire_hot,
        ),
        (
            [
                (0.0, 0.04, 0.02),
                (0.95, 0.14, -0.32),
                (2.05, 0.10, 0.05),
                (2.95, 0.06, 0.18),
                (3.08, 0.04, -0.08),
            ],
            [0.22, 0.18, 0.14, 0.09, 0.015],
            mat_fire_warm,
        ),
        (
            [
                (0.0, -0.10, -0.04),
                (0.78, -0.22, -0.52),
                (1.72, -0.16, -0.42),
                (2.48, -0.10, -0.18),
                (2.58, -0.08, -0.42),
            ],
            [0.18, 0.15, 0.12, 0.08, 0.015],
            mat_fire_warm,
        ),
        (
            [
                (0.0, 0.08, 0.08),
                (0.65, 0.18, 0.12),
                (1.35, 0.16, 0.52),
                (1.78, 0.12, 0.72),
            ],
            [0.15, 0.12, 0.08, 0.015],
            mat_fire_hot,
        ),
    ]
    for t_i, (t_pts, t_w, t_mat) in enumerate(tail_defs):
        create_3d_feather_blade(
            f"TailPlume_{t_i:02d}",
            t_pts,
            t_w,
            0.04,
            0.12,
            col_tail,
            t_mat,
            mat_outline,
            outline_thickness * 0.8,
            parent=tail_pivot,
            up_hint=(0.0, 1.0, 0.0),
        )

    # -----------------------------------------------------------------------
    # 06_Flame_Aura & 07_Embers: Swirling 3D Fire Ribbons Framing the Phoenix
    # -----------------------------------------------------------------------
    aura_ribbons = [
        # Foreground S-wave fire ribbon sweeping below chest & curling up on left
        (
            [
                (0.85, -0.62, 0.18),
                (-0.25, -0.68, 0.06),
                (-1.35, -0.52, 0.42),
                (-1.95, -0.35, 1.12),
                (-1.68, -0.28, 1.52),
            ],
            [0.26, 0.25, 0.19, 0.10, 0.015],
            mat_fire_hot,
        ),
        (
            [
                (0.35, -0.56, 0.08),
                (-0.65, -0.58, 0.10),
                (-1.35, -0.42, 0.48),
                (-1.58, -0.30, 0.98),
            ],
            [0.21, 0.17, 0.11, 0.015],
            mat_fire_warm,
        ),
        (
            [
                (-0.25, -0.52, 0.02),
                (-1.15, -0.48, 0.06),
                (-1.88, -0.36, 0.36),
                (-2.28, -0.26, 0.76),
            ],
            [0.18, 0.14, 0.09, 0.015],
            mat_fire_warm,
        ),
        # Lower-right counter-wave fire ribbon across foreground
        (
            [
                (0.20, -0.65, 0.12),
                (1.15, -0.62, 0.08),
                (1.95, -0.52, 0.36),
                (2.35, -0.42, 0.68),
            ],
            [0.24, 0.20, 0.13, 0.015],
            mat_fire_hot,
        ),
    ]
    for a_i, (a_pts, a_w, a_mat) in enumerate(aura_ribbons):
        create_3d_feather_blade(
            f"AuraFlame_{a_i:02d}",
            a_pts,
            a_w,
            0.045,
            0.08,
            col_aura,
            a_mat,
            mat_outline,
            outline_thickness * 0.7,
            parent=root_pivot,
            up_hint=(0.0, 1.0, 0.0),
        )

    # 3D floating ember crystals
    ember_coords = [
        (-2.25, -0.2, 1.62, 0.050, mat_fire_hot),
        (-1.75, -0.3, 1.88, 0.042, mat_gold_beak),
        (-2.48, -0.1, 1.08, 0.045, mat_fire_warm),
        (-1.48, -0.2, 2.12, 0.036, mat_fire_hot),
        (-2.55, -0.2, 0.32, 0.040, mat_fire_warm),
        (0.88, -0.1, 2.35, 0.044, mat_gold_beak),
        (2.45, -0.2, 1.55, 0.045, mat_fire_hot),
    ]
    for e_i, (ex, ey, ez, er, emat) in enumerate(ember_coords):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1, radius=er, location=(ex, ey, ez)
        )
        eo = bpy.context.active_object
        assert eo is not None
        eo.name = f"Ember_{e_i:02d}"
        eo.data.materials.append(emat)
        for c_old in list(eo.users_collection):
            c_old.objects.unlink(eo)
        col_embers.objects.link(eo)
        eo.parent = root_pivot

    return {
        "root": root_pivot,
        "body": body_pivot,
        "head": head_pivot,
        "near_wing": near_wing_pivot,
        "far_wing": far_wing_pivot,
        "tail": tail_pivot,
    }


def aim_object_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_lighting_and_world(theme_name: str) -> None:
    theme = THEMES.get(theme_name, THEMES["obsidian_fire"])
    scene = bpy.context.scene

    world = bpy.data.worlds.new("PhoenixWorld")
    scene.world = world
    wtree = world.node_tree
    assert wtree is not None
    bg_node = wtree.nodes.get("Background")
    if bg_node is not None:
        bg_node.inputs["Color"].default_value = hex_rgba(theme["bg"][0])
        bg_node.inputs["Strength"].default_value = 1.0

    # Calibrated anime cel lighting for rich crimson->orange->gold bands
    key_data = bpy.data.lights.new("Sun_Key", type="SUN")
    key_data.energy = 1.85
    key_data.use_shadow = False
    key_obj = bpy.data.objects.new("Sun_Key", key_data)
    key_obj.location = Vector((-5.5, -5.0, 5.5))
    aim_object_at(key_obj, Vector((0.0, 0.0, 0.8)))
    scene.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new("Sun_FireGlow", type="SUN")
    fill_data.energy = 0.42
    fill_data.use_shadow = False
    fill_obj = bpy.data.objects.new("Sun_FireGlow", fill_data)
    fill_obj.location = Vector((-1.5, -7.0, -2.5))
    aim_object_at(fill_obj, Vector((0.2, 0.0, 0.8)))
    scene.collection.objects.link(fill_obj)


def apply_pose_and_layers(cfg: dict) -> None:
    pose = cfg.get("pose", {})
    pivot_map = {
        "Body_Pivot": pose.get("body_rot_deg", [0.0, 0.0, 0.0]),
        "Head_Pivot": pose.get("head_rot_deg", [0.0, 0.0, 0.0]),
        "Near_Wing_Pivot": pose.get("near_wing_rot_deg", [0.0, 0.0, 0.0]),
        "Far_Wing_Pivot": pose.get("far_wing_rot_deg", [0.0, 0.0, 0.0]),
        "Tail_Pivot": pose.get("tail_rot_deg", [0.0, 0.0, 0.0]),
    }
    for obj_name, degs in pivot_map.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is not None:
            rx, ry, rz = [math.radians(v) for v in degs]
            obj.rotation_euler = Euler(
                (
                    obj.rotation_euler.x + rx,
                    obj.rotation_euler.y + ry,
                    obj.rotation_euler.z + rz,
                ),
                "XYZ",
            )

    layers = cfg.get("layers", {})
    layer_col_map = {
        "head": "01_Head_Crest",
        "body": "02_Body_Neck",
        "near_wing": "03_Near_Wing",
        "far_wing": "04_Far_Wing",
        "tail": "05_Tail_Plumes",
        "flame_aura": "06_Flame_Aura",
        "embers": "07_Embers",
    }
    for key, col_name in layer_col_map.items():
        enabled = bool(layers.get(key, True))
        col = bpy.data.collections.get(col_name)
        if col is not None:
            col.hide_render = not enabled
            col.hide_viewport = not enabled


def setup_camera(cfg: dict) -> bpy.types.Object:
    cam_cfg = cfg.get("camera", {})
    preset = cam_cfg.get("preset", "closeup_cutin")

    if preset == "closeup_cutin":
        # 3/4 dynamic close-up framing: beak + aura on left, head at Golden Cut
        loc = Vector((-0.65, -7.85, 1.25))
        target = Vector((0.28, 0.0, 1.08))
        fov_deg = float(cam_cfg.get("fov_deg", 34.0))
        roll_deg = 0.0
    elif preset == "soaring_three_quarter":
        loc = Vector((0.45, -11.5, 1.45))
        target = Vector((0.85, 0.0, 0.65))
        fov_deg = float(cam_cfg.get("fov_deg", 35.0))
        roll_deg = -4.0
    else:
        loc = Vector(cam_cfg.get("location", [-0.65, -7.85, 1.25]))
        target = Vector(cam_cfg.get("look_at", [0.28, 0.0, 1.08]))
        fov_deg = float(cam_cfg.get("fov_deg", 34.0))
        roll_deg = float(cam_cfg.get("roll_deg", 0.0))

    cam_data = bpy.data.cameras.new("Phoenix_Camera")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(fov_deg)

    cam_obj = bpy.data.objects.new("Phoenix_Camera", cam_data)
    cam_obj.location = loc
    aim_object_at(cam_obj, target)
    if abs(roll_deg) > 1e-4:
        cam_obj.rotation_euler.rotate_axis("Z", math.radians(roll_deg))

    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def main() -> None:
    argv = sys.argv
    json_arg = argv[argv.index("--") + 1]
    params = json.loads(Path(json_arg).read_text(encoding="utf-8"))

    cfg = params["config"]
    blend_path = Path(params["blend_path"])
    glb_path = Path(params["glb_path"])
    render_path = Path(params["render_path"])

    style = cfg.get("style", {})
    blender_cfg = cfg.get("blender", {})
    theme_name = style.get("theme", "obsidian_fire")
    outline_thickness = float(style.get("outline_thickness", 0.022))

    if blender_cfg.get("use_existing_blend", False) and blend_path.exists():
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    else:
        clear_scene()
        build_phoenix_rig(theme_name=theme_name, outline_thickness=outline_thickness)
        setup_lighting_and_world(theme_name=theme_name)

    apply_pose_and_layers(cfg)
    if bpy.context.scene.camera is None or not blender_cfg.get(
        "use_existing_blend", False
    ):
        setup_camera(cfg)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = int(style.get("render_samples", 16))
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    gw = int(style.get("grid_width", 105))
    gh = int(style.get("grid_height", 45))
    scene.render.resolution_x = gw * 12
    scene.render.resolution_y = gh * 12
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(render_path)

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    if not blender_cfg.get("use_existing_blend", False):
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    if blender_cfg.get("export_glb", True):
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            export_apply=True,
        )

    render_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered 3D scene -> {render_path}")


if __name__ == "__main__":
    main()
