"""
SLM 流道薄壁与窜腔检测工具 v5.3（桌面 GUI 版）

基于 v4 最终版核心算法 + Tkinter 图形界面

修订记录：
v5.3 - 适配 trimesh 4.x（移除 pyembree 依赖警告，
       更新射线后端检测，兼容 remove_degenerate_faces）
v5.2 - 增加 Embree 后端检测日志
v5.1 - 修复子线程 PyVista 崩溃、恢复日志文件、
       恢复完整返回值、分离报告与可视化
v5.0 - 初始 GUI 版本
"""

import json
import sys
import numpy as np
import pyvista as pv
import trimesh
import os
import csv
import logging
import warnings
import gc
import threading
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext
from collections import deque, defaultdict

warnings.filterwarnings("ignore", category=UserWarning)


class FlowChannelChecker:

    def __init__(self, config_path="config.json"):
        if not os.path.exists(config_path):
            self._create_default_config(config_path)
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self._validate_config()
        self.tmesh = None
        self.mesh = None
        self._face_thicknesses = None
        self._face_labels = None
        self.thin_wall_regions = []
        self.cross_leak_pairs = []

    def _create_default_config(self, config_path):
        default_config = {
            "min_wall_thickness": 0.6,
            "max_search_dist": 10.0,
            "min_valid_dist": 0.05,
            "min_region_area": 1.0,
            "cross_leak_threshold": 0.8,
            "analysis_mode": "auto",
            "ray_chunk_size": 200000
        }
        with open(config_path, "w", encoding='utf-8') as f:
            json.dump(default_config, f, indent=2, ensure_ascii=False)
        logging.info("已生成默认配置: %s", config_path)

    def _validate_config(self):
        schema = {
            "min_wall_thickness": {"type": (int, float), "min": 0, "max": 100, "required": True},
            "max_search_dist": {"type": (int, float), "min": 0, "max": 10000, "required": True},
            "min_valid_dist": {"type": (int, float), "min": 0, "max": 10, "required": False, "default": 0.05},
            "min_region_area": {"type": (int, float), "min": 0, "max": 10000, "required": False, "default": 1.0},
            "cross_leak_threshold": {"type": (int, float), "min": 0, "max": 100, "required": False, "default": 0.8},
            "ray_chunk_size": {"type": int, "min": 0, "max": 10000000, "required": False, "default": 200000},
        }
        for key, rules in schema.items():
            val = self.config.get(key)
            if val is None:
                if rules["required"]:
                    raise ValueError(f"配置缺失必填项: {key}")
                self.config[key] = rules["default"]
                continue
            if not isinstance(val, rules["type"]):
                raise TypeError(f"配置项 {key} 类型错误: 期望 {rules['type']}，实际 {type(val)}")
            if val <= rules["min"] or val > rules["max"]:
                raise ValueError(f"配置项 {key}={val} 超出范围 ({rules['min']}, {rules['max']}]")

    def _ray_query_chunked(self, origins, directions):
        chunk_size = self.config.get("ray_chunk_size", 200000)
        n = len(origins)
        if n <= chunk_size:
            try:
                return self.tmesh.ray.intersects_location(
                    ray_origins=origins,
                    ray_directions=directions,
                    multiple_hits=True
                )
            except Exception as e:
                logging.error("射线引擎调用失败: %s", e)
                return (np.empty((0, 3)), np.empty(0, dtype=int), np.empty(0, dtype=int))
        n_chunks = max(1, (n + chunk_size - 1) // chunk_size)
        logging.info("模型较大，射线查询分 %d 块执行（每块 %d 条）", n_chunks, chunk_size)
        all_locations = []
        all_index_ray = []
        all_index_tri = []
        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, n)
            logging.info("  分块 %d/%d（射线 %d-%d）", i + 1, n_chunks, start, end - 1)
            try:
                loc, idx_ray, idx_tri = self.tmesh.ray.intersects_location(
                    ray_origins=origins[start:end],
                    ray_directions=directions[start:end],
                    multiple_hits=True
                )
                if len(loc) > 0:
                    all_locations.append(loc)
                    all_index_ray.append(idx_ray + start)
                    all_index_tri.append(idx_tri)
            except Exception as e:
                logging.error("第 %d 块射线查询失败: %s", i + 1, e)
        if all_locations:
            return (np.concatenate(all_locations), np.concatenate(all_index_ray), np.concatenate(all_index_tri))
        return (np.empty((0, 3)), np.empty(0, dtype=int), np.empty(0, dtype=int))

    def load_and_clean_mesh(self, stl_path):
        if not os.path.exists(stl_path):
            raise FileNotFoundError(f"文件不存在: {stl_path}")
        if os.path.getsize(stl_path) == 0:
            raise ValueError(f"文件为空: {stl_path}")
        logging.info("加载模型: %s", stl_path)
        self.tmesh = trimesh.load(stl_path, force='mesh')
        try:
            self.tmesh.remove_degenerate_faces()
        except AttributeError:
            self.tmesh.update_faces(self.tmesh.nondegenerate_faces())
        self.tmesh.remove_unreferenced_vertices()
        self.tmesh.fix_normals()
        if len(self.tmesh.faces) == 0:
            raise ValueError("模型面片数为 0，请检查文件是否损坏")
        if not self.tmesh.is_watertight:
            logging.warning("模型非水密体，将分析所有面片（无法区分内外表面）")
        if not self.tmesh.is_volume:
            logging.warning("模型不构成有效体积")
        vertices = self.tmesh.vertices
        faces_pv = np.column_stack((np.full(len(self.tmesh.faces), 3), self.tmesh.faces)).flatten()
        self.mesh = pv.PolyData(vertices, faces_pv)
        logging.info("模型加载完成 | 顶点: %d | 面片: %d | 水密: %s",
                     len(self.tmesh.vertices), len(self.tmesh.faces),
                     "是" if self.tmesh.is_watertight else "否")

    def _get_connected_components(self, num_faces):
        edges = self.tmesh.face_adjacency
        for param_name in ['node_count', 'num_nodes']:
            try:
                return trimesh.graph.connected_components(edges, **{param_name: num_faces})
            except TypeError:
                continue
        logging.warning("connected_components 参数兼容失败，孤立面片可能被遗漏")
        return trimesh.graph.connected_components(edges)

    def identify_cavities(self):
        num_faces = len(self.tmesh.faces)
        labels = np.full(num_faces, -1, dtype=int)
        if not self.tmesh.is_watertight:
            logging.info("非水密模型：跳过内外分离，所有面片纳入分析范围")
            labels[:] = 0
            self._face_labels = labels
            return labels
        try:
            components = self._get_connected_components(num_faces)
            if len(components) <= 1:
                logging.info("模型为单一连通拓扑体，所有面片纳入分析")
                labels[:] = 0
                self._face_labels = labels
                return labels
            volumes = []
            for comp_indices in components:
                try:
                    submesh = trimesh.Trimesh(
                        vertices=self.tmesh.vertices,
                        faces=self.tmesh.faces[comp_indices],
                        process=False
                    )
                    volumes.append(abs(submesh.volume))
                except Exception:
                    volumes.append(0.0)
            sorted_comp_idx = np.argsort(volumes)[::-1]
            logging.info("检测到 %d 个独立拓扑壳体，最大体为外壳", len(components))
            cavity_id = 0
            for rank, comp_idx in enumerate(sorted_comp_idx):
                original_face_indices = components[comp_idx]
                if rank == 0:
                    labels[original_face_indices] = -1
                    logging.info("  外壳: %d 个面片, 体积 %.1f mm3",
                                 len(original_face_indices), volumes[comp_idx])
                else:
                    labels[original_face_indices] = cavity_id
                    logging.info("  腔体 #%d: %d 个面片, 体积 %.1f mm3",
                                 cavity_id, len(original_face_indices), volumes[comp_idx])
                    cavity_id += 1
        except Exception as e:
            logging.warning("拓扑图分割异常: %s，所有面片纳入分析", e)
            labels[:] = 0
        self._face_labels = labels
        n_internal = int(np.sum(labels >= 0))
        n_external = int(np.sum(labels == -1))
        n_cavities = len(set(labels[labels >= 0].tolist())) if n_internal > 0 else 0
        logging.info("面片分类完成 | 外壳面: %d | 流道腔体面: %d | 腔体数量: %d",
                     n_external, n_internal, n_cavities)
        return labels

    def estimate_wall_thickness(self):
        mode = self.config.get("analysis_mode", "auto")
        max_search_dist = self.config["max_search_dist"]
        min_valid_dist = self.config.get("min_valid_dist", 0.05)
        centers = self.tmesh.triangles_center
        normals = self.tmesh.face_normals
        num_faces = len(centers)
        if self._face_labels is None:
            self.identify_cavities()
        has_classified = (np.any(self._face_labels == -1) and np.any(self._face_labels >= 0))
        if mode == "internal_only" and has_classified:
            analyze_mask = (self._face_labels >= 0)
            logging.info("内腔模式：仅分析已识别的内腔面片")
        elif mode == "auto":
            if has_classified:
                analyze_mask = (self._face_labels >= 0)
                logging.info("自动模式：检测到内外分离，仅分析内腔面片")
            else:
                analyze_mask = np.ones(num_faces, dtype=bool)
                logging.info("自动模式：未区分内外，分析所有面片")
        else:
            analyze_mask = np.ones(num_faces, dtype=bool)
            if mode == "internal_only" and not has_classified:
                logging.warning("配置为 internal_only 但未能区分内外，退化为分析所有面片")
        analyze_indices = np.where(analyze_mask)[0]
        logging.info("壁厚分析 | 模式: %s | 分析面片: %d / %d", mode, len(analyze_indices), num_faces)
        thicknesses = np.full(num_faces, np.inf)
        if len(analyze_indices) == 0:
            logging.warning("没有需要分析的面片")
            self._face_thicknesses = thicknesses
            return thicknesses
        diag_length = np.linalg.norm(self.tmesh.bounds[1] - self.tmesh.bounds[0])
        epsilon = max(diag_length * 1e-6, 1e-6)
        ray_origins = centers[analyze_indices] - normals[analyze_indices] * epsilon
        ray_directions = -normals[analyze_indices]
        logging.info("射线追踪 | 射线数: %s | 预计: %s",
                     f"{len(ray_origins):,}",
                     "<1秒" if len(ray_origins) < 100000 else (
                         "约数秒" if len(ray_origins) < 500000 else "可能需要数分钟"))
        locations, index_ray, index_tri = self._ray_query_chunked(ray_origins, ray_directions)
        if len(locations) > 0:
            dists = np.linalg.norm(locations - ray_origins[index_ray], axis=1)
            global_ray_face = analyze_indices[index_ray]
            not_self_hit = (index_tri != global_ray_face)
            far_enough = (dists > min_valid_dist)
            close_enough = (dists <= max_search_dist)
            valid = not_self_hit & far_enough & close_enough
            if np.any(valid):
                np.minimum.at(thicknesses, global_ray_face[valid], dists[valid])
            logging.info("射线过滤 | 总: %d | 自相交: %d | 近距噪声: %d | 超远: %d | 有效: %d",
                         len(dists),
                         int(np.sum(~not_self_hit)),
                         int(np.sum(not_self_hit & ~far_enough)),
                         int(np.sum(not_self_hit & far_enough & ~close_enough)),
                         int(np.sum(valid)))
        self._face_thicknesses = thicknesses
        return thicknesses

    def detect_cross_leak(self):
        if self._face_labels is None:
            self.identify_cavities()
        cavity_ids = set(self._face_labels[self._face_labels >= 0].tolist())
        if len(cavity_ids) < 2:
            logging.info("仅检测到 %d 个腔体（需 >=2 才能进行窜腔分析），跳过", len(cavity_ids))
            if len(cavity_ids) == 0:
                logging.info("  原因：未识别到任何内部腔体")
            elif len(cavity_ids) == 1:
                logging.info("  原因：只有一个腔体，无跨腔体风险")
            return []
        threshold = self.config.get("cross_leak_threshold", 0.8)
        min_valid_dist = self.config.get("min_valid_dist", 0.05)
        max_search_dist = self.config["max_search_dist"]
        centers = self.tmesh.triangles_center
        normals = self.tmesh.face_normals
        diag_length = np.linalg.norm(self.tmesh.bounds[1] - self.tmesh.bounds[0])
        epsilon = max(diag_length * 1e-6, 1e-6)
        internal_indices = np.where(self._face_labels >= 0)[0]
        ray_origins = centers[internal_indices] - normals[internal_indices] * epsilon
        ray_directions = -normals[internal_indices]
        logging.info("窜腔检测 | 分析 %d 个内腔面片...", len(internal_indices))
        locations, index_ray, index_tri = self._ray_query_chunked(ray_origins, ray_directions)
        cross_leak_results = []
        if len(locations) > 0:
            dists = np.linalg.norm(locations - ray_origins[index_ray], axis=1)
            global_source_face = internal_indices[index_ray]
            not_self = (index_tri != global_source_face)
            valid_dist = (dists > min_valid_dist) & (dists <= max_search_dist)
            valid = not_self & valid_dist
            if np.any(valid):
                v_source = global_source_face[valid]
                v_target = index_tri[valid]
                v_dists = dists[valid]
                source_labels = self._face_labels[v_source]
                target_labels = self._face_labels[v_target]
                cross_cavity = (target_labels >= 0) & (source_labels != target_labels)
                if np.any(cross_cavity):
                    cc_source = v_source[cross_cavity]
                    cc_dists = v_dists[cross_cavity]
                    cc_s_labels = source_labels[cross_cavity]
                    cc_t_labels = target_labels[cross_cavity]
                    pair_data = defaultdict(list)
                    for s_lab, t_lab, d, s_face in zip(cc_s_labels, cc_t_labels, cc_dists, cc_source):
                        pair_key = (min(int(s_lab), int(t_lab)), max(int(s_lab), int(t_lab)))
                        pair_data[pair_key].append({"dist": d, "source_face": int(s_face)})
                    for (cav_a, cav_b), records in pair_data.items():
                        dists_arr = np.array([r["dist"] for r in records])
                        min_dist = float(dists_arr.min())
                        min_idx = int(np.argmin(dists_arr))
                        risk_level = ("高危" if min_dist < threshold * 0.5
                                      else "警告" if min_dist < threshold
                                      else "安全")
                        risk_faces = set(r["source_face"] for r in records if r["dist"] < threshold)
                        result = {
                            "cavity_a": cav_a,
                            "cavity_b": cav_b,
                            "min_distance_mm": round(min_dist, 3),
                            "mean_distance_mm": round(float(dists_arr.mean()), 3),
                            "risk_level": risk_level,
                            "risk_face_count": len(risk_faces),
                            "closest_point": centers[records[min_idx]["source_face"]].tolist(),
                        }
                        cross_leak_results.append(result)
                        if risk_level != "安全":
                            logging.warning("窜腔风险 [%s] | 腔体 #%d <-> #%d | 最小距离: %.3f mm | 风险面片: %d",
                                            risk_level, cav_a, cav_b, min_dist, len(risk_faces))
        if not cross_leak_results:
            logging.info("未检测到窜腔风险")
        self.cross_leak_pairs = cross_leak_results
        return cross_leak_results

    def extract_thin_wall_features(self, thicknesses):
        min_thickness = self.config["min_wall_thickness"]
        min_region_area = self.config.get("min_region_area", 1.0)
        thin_mask = thicknesses < min_thickness
        thin_face_indices = np.where(thin_mask)[0]
        if len(thin_face_indices) == 0:
            return []
        logging.info("检测到 %d 个面片低于壁厚阈值 %.3f mm，提取连通域...",
                     len(thin_face_indices), min_thickness)
        edges = self.tmesh.face_adjacency
        both_thin = thin_mask[edges[:, 0]] & thin_mask[edges[:, 1]]
        valid_edges = edges[both_thin]
        adj = defaultdict(list)
        for f1, f2 in valid_edges:
            adj[f1].append(f2)
            adj[f2].append(f1)
        visited = set()
        raw_regions = []
        for f_idx in thin_face_indices:
            if f_idx in visited:
                continue
            queue = deque([f_idx])
            region = {f_idx}
            visited.add(f_idx)
            while queue:
                cur = queue.popleft()
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        region.add(nb)
                        queue.append(nb)
            raw_regions.append(list(region))
        areas = self.tmesh.area_faces
        filtered = []
        noise_count = 0
        for region in raw_regions:
            if float(areas[region].sum()) >= min_region_area:
                filtered.append(region)
            else:
                noise_count += 1
        filtered.sort(key=len, reverse=True)
        logging.info("薄壁提取 | 原始: %d | 噪音过滤: %d（< %.1f mm2）| 有效: %d",
                     len(raw_regions), noise_count, min_region_area, len(filtered))
        return filtered

    def _build_thin_wall_mesh(self):
        if not self.thin_wall_regions:
            return None
        all_faces = np.concatenate(self.thin_wall_regions)
        cells = np.column_stack((np.full(len(all_faces), 3), self.tmesh.faces[all_faces])).flatten()
        return pv.PolyData(self.tmesh.vertices, cells)

    def generate_report(self, output_dir="report"):
        if self.mesh is None or self.tmesh is None:
            logging.error("模型未加载，无法生成报告")
            return
        if self._face_thicknesses is None:
            logging.error("壁厚未计算，无法生成报告")
            return
        os.makedirs(output_dir, exist_ok=True)
        self._write_thin_wall_csv(output_dir)
        self._write_cross_leak_csv(output_dir)
        logging.info("CSV 报告已导出至: %s", output_dir)

    def _write_thin_wall_csv(self, output_dir):
        areas = self.tmesh.area_faces
        centers = self.tmesh.triangles_center
        thicknesses = self._face_thicknesses
        rows = []
        for i, region in enumerate(self.thin_wall_regions):
            region_areas = areas[region]
            total_area = float(region_areas.sum())
            centroid = (np.average(centers[region], weights=region_areas, axis=0)
                        if total_area > 0 else centers[region][0])
            finite_t = thicknesses[region]
            finite_t = finite_t[np.isfinite(finite_t)]
            cavity_info = "N/A"
            if self._face_labels is not None:
                cavity_info = ",".join(str(l) for l in sorted(set(self._face_labels[region].tolist())))
            rows.append({
                "区域ID": i + 1,
                "质心X": round(float(centroid[0]), 3),
                "质心Y": round(float(centroid[1]), 3),
                "质心Z": round(float(centroid[2]), 3),
                "面积_mm2": round(total_area, 3),
                "面片数": len(region),
                "最小壁厚_mm": round(float(finite_t.min()), 3) if len(finite_t) > 0 else None,
                "平均壁厚_mm": round(float(finite_t.mean()), 3) if len(finite_t) > 0 else None,
                "所属腔体": cavity_info,
            })
        if rows:
            csv_path = os.path.join(output_dir, "thin_wall_summary.csv")
            with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            logging.info("薄壁报告: %s（%d 条）", csv_path, len(rows))

    def _write_cross_leak_csv(self, output_dir):
        if not self.cross_leak_pairs:
            return
        rows = []
        for item in self.cross_leak_pairs:
            rows.append({
                "腔体A": item["cavity_a"],
                "腔体B": item["cavity_b"],
                "最小距离_mm": item["min_distance_mm"],
                "平均距离_mm": item["mean_distance_mm"],
                "风险等级": item["risk_level"],
                "风险面片数": item["risk_face_count"],
                "最近点X": round(item["closest_point"][0], 3),
                "最近点Y": round(item["closest_point"][1], 3),
                "最近点Z": round(item["closest_point"][2], 3),
            })
        csv_path = os.path.join(output_dir, "cross_leak_summary.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        logging.info("窜腔报告: %s（%d 条）", csv_path, len(rows))

    def show_interactive_window(self, thin_mesh=None):
        if self.mesh is None:
            logging.warning("无模型数据，无法启动可视化")
            return
        try:
            plotter = pv.Plotter(off_screen=False, title="SLM 流道薄壁与窜腔检测结果")
            plotter.add_mesh(self.mesh, color="lightblue", opacity=0.3)
            plotter.add_text("蓝色=外壳", position="upper_left", font_size=8, color="steelblue")
            has_separation = (self._face_labels is not None
                              and np.any(self._face_labels == -1)
                              and np.any(self._face_labels >= 0))
            if has_separation:
                int_faces = np.where(self._face_labels >= 0)[0]
                int_cells = np.column_stack((np.full(len(int_faces), 3), self.tmesh.faces[int_faces])).flatten()
                plotter.add_mesh(pv.PolyData(self.tmesh.vertices, int_cells), color="cyan", opacity=0.5)
                plotter.add_text("青色=内腔  红色=薄壁风险", position="upper_right", font_size=8, color="darkred")
            else:
                plotter.add_text("红色=薄壁风险区域", position="upper_right", font_size=8, color="darkred")
            if thin_mesh is not None:
                plotter.add_mesh(thin_mesh, color="red", opacity=0.8)
            plotter.enable_anti_aliasing()
            plotter.show()
        except Exception as e:
            logging.warning("3D 窗口启动失败: %s", e)

    def run_check(self, stl_path):
        self.load_and_clean_mesh(stl_path)
        self.identify_cavities()
        thicknesses = self.estimate_wall_thickness()
        finite_vals = thicknesses[np.isfinite(thicknesses)]
        if len(finite_vals) > 0:
            logging.info("壁厚统计 | 最小: %.3f | 平均: %.3f | 最大: %.3f | 有效面片: %.1f%%",
                         finite_vals.min(), finite_vals.mean(), finite_vals.max(),
                         100.0 * len(finite_vals) / len(thicknesses))
        else:
            logging.warning("未探测到任何有效壁厚")
        self.thin_wall_regions = self.extract_thin_wall_features(thicknesses)
        if self.thin_wall_regions:
            total_thin = sum(len(r) for r in self.thin_wall_regions)
            logging.warning("发现 %d 个有效薄壁区域（阈值 %.3f mm），共 %d 个面片",
                            len(self.thin_wall_regions), self.config["min_wall_thickness"], total_thin)
        cross_leaks = self.detect_cross_leak()
        self.generate_report()
        return {
            "min_thickness": float(finite_vals.min()) if len(finite_vals) > 0 else None,
            "mean_thickness": float(finite_vals.mean()) if len(finite_vals) > 0 else None,
            "max_thickness": float(finite_vals.max()) if len(finite_vals) > 0 else None,
            "valid_face_ratio": len(finite_vals) / len(thicknesses) if len(thicknesses) > 0 else 0,
            "thin_region_count": len(self.thin_wall_regions),
            "thin_face_count": sum(len(r) for r in self.thin_wall_regions),
            "total_face_count": len(thicknesses),
            "is_watertight": self.tmesh.is_watertight,
            "cavity_count": len(set(self._face_labels[self._face_labels >= 0].tolist())) if np.any(self._face_labels >= 0) else 0,
            "cavity_separation": bool(np.any(self._face_labels == -1) and np.any(self._face_labels >= 0)),
            "cross_leak_risk_count": len([c for c in cross_leaks if c["risk_level"] != "安全"]),
            "cross_leak_total_pairs": len(cross_leaks),
            "cross_leak_details": cross_leaks,
        }

    def get_face_thicknesses(self):
        if self._face_thicknesses is None:
            raise RuntimeError("请先执行 run_check()")
        return self._face_thicknesses.copy()

    def cleanup(self):
        self.mesh = None
        self.tmesh = None
        self._face_thicknesses = None
        self._face_labels = None
        self.thin_wall_regions = []
        self.cross_leak_pairs = []


def detect_ray_backend():
    try:
        test_mesh = trimesh.creation.box()
        ray_class = type(test_mesh.ray).__name__
        if 'embree' in ray_class.lower():
            return "Embree", ray_class
        else:
            return "trimesh 内置引擎", ray_class
    except Exception:
        return "未知", "detection failed"


def detect_environment():
    lines = []
    lines.append("Python: %s" % sys.version.split()[0])
    try:
        lines.append("trimesh: %s" % trimesh.__version__)
    except Exception:
        lines.append("trimesh: unknown")
    try:
        lines.append("numpy: %s" % np.__version__)
    except Exception:
        lines.append("numpy: unknown")
    try:
        lines.append("pyvista: %s" % pv.__version__)
    except Exception:
        lines.append("pyvista: unknown")
    try:
        import scipy
        lines.append("scipy: %s" % scipy.__version__)
    except ImportError:
        lines.append("scipy: not found")
    backend_name, backend_info = detect_ray_backend()
    lines.append("射线引擎: %s (%s)" % (backend_name, backend_info))
    return lines


class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)
        def append():
            self.text_widget.configure(state='normal')
            self.text_widget.insert(tk.END, msg + '\n')
            self.text_widget.configure(state='disabled')
            self.text_widget.yview(tk.END)
        self.text_widget.after(0, append)


class SLMCheckerGUI:

    DEFAULT_CONFIG = {
        "min_wall_thickness": 0.6,
        "max_search_dist": 10.0,
        "min_valid_dist": 0.05,
        "min_region_area": 1.0,
        "cross_leak_threshold": 0.8,
        "analysis_mode": "auto",
        "ray_chunk_size": 200000
    }

    def __init__(self, root):
        self.root = root
        self.root.title("SLM 流道薄壁与窜腔检测系统 v5.3")
        self.root.geometry("700x780")
        self.config_path = "config.json"
        self._last_checker = None
        self._last_results = None
        if not os.path.exists(self.config_path):
            with open(self.config_path, "w", encoding='utf-8') as f:
                json.dump(self.DEFAULT_CONFIG, f, indent=2, ensure_ascii=False)
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self._build_ui()
        self._setup_logging()

    def _setup_logging(self):
        logger = logging.getLogger()
        logger.handlers = []
        fmt = logging.Formatter('[%(levelname)s] %(asctime)s - %(message)s', datefmt="%H:%M:%S")
        text_handler = TextHandler(self.log_text)
        text_handler.setFormatter(fmt)
        logger.addHandler(text_handler)
        file_handler = logging.FileHandler("slm_check.log", encoding="utf-8", mode="w")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(fmt)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)
        logging.info("=" * 50)
        logging.info("SLM 流道薄壁检测工具 v5.3")
        logging.info("=" * 50)
        env_lines = detect_environment()
        for line in env_lines:
            logging.info("  %s", line)
        logging.info("-" * 50)
        backend_name, backend_info = detect_ray_backend()
        if "Embree" in backend_name:
            logging.info("射线追踪后端: Embree 高速模式")
        else:
            logging.info("射线追踪后端: %s (%s)", backend_name, backend_info)
            logging.info("trimesh %s 内置引擎已优化，可正常使用", trimesh.__version__)
        logging.info("=" * 50)
        logging.info("界面初始化完成，请选择 STL 文件开始检测")

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        file_frame = ttk.LabelFrame(main_frame, text="模型选择", padding="10")
        file_frame.pack(fill=tk.X, pady=(0, 10))
        self.file_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.file_path_var, width=50).pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        ttk.Button(file_frame, text="浏览 STL...", command=self.select_file).pack(side=tk.LEFT)
        param_frame = ttk.LabelFrame(main_frame, text="检测参数（自动同步至 config.json）", padding="10")
        param_frame.pack(fill=tk.X, pady=(0, 10))
        self.entries = {}
        params = [
            ("壁厚报警阈值 (mm):", "min_wall_thickness"),
            ("面积降噪阈值 (mm2):", "min_region_area"),
            ("窜腔报警阈值 (mm):", "cross_leak_threshold"),
            ("自交过滤距离 (mm):", "min_valid_dist"),
            ("最大搜索深度 (mm):", "max_search_dist"),
            ("射线分块大小:", "ray_chunk_size"),
        ]
        for i, (label_text, key) in enumerate(params):
            ttk.Label(param_frame, text=label_text).grid(row=i, column=0, sticky=tk.W, pady=3)
            var = tk.StringVar(value=str(self.config.get(key, "")))
            entry = ttk.Entry(param_frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, sticky=tk.E, pady=3, padx=(10, 0))
            self.entries[key] = var
        row_mode = len(params)
        ttk.Label(param_frame, text="分析模式:").grid(row=row_mode, column=0, sticky=tk.W, pady=3)
        self.mode_var = tk.StringVar(value=self.config.get("analysis_mode", "auto"))
        mode_cb = ttk.Combobox(param_frame, textvariable=self.mode_var,
                               values=["auto", "internal_only", "all_surfaces"],
                               state="readonly", width=13)
        mode_cb.grid(row=row_mode, column=1, sticky=tk.E, pady=3, padx=(10, 0))
        btn_frame = ttk.Frame(param_frame)
        btn_frame.grid(row=row_mode + 1, column=0, columnspan=2, pady=(10, 0))
        ttk.Button(btn_frame, text="保存参数", command=self.save_config).pack(side=tk.LEFT, padx=5)
        self.run_btn = ttk.Button(btn_frame, text="开始检测", command=self.start_check_thread)
        self.run_btn.pack(side=tk.LEFT, padx=5)
        self.view_btn = ttk.Button(btn_frame, text="查看3D结果", command=self.show_3d_result, state=tk.DISABLED)
        self.view_btn.pack(side=tk.LEFT, padx=5)
        self.progress = ttk.Progressbar(btn_frame, mode='indeterminate', length=120)
        self.progress.pack(side=tk.LEFT, padx=10)
        log_frame = ttk.LabelFrame(main_frame, text="运行日志", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, state='disabled', font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def select_file(self):
        file_path = filedialog.askopenfilename(title="选择 STL 模型文件", filetypes=[("STL Files", "*.stl")])
        if file_path:
            self.file_path_var.set(file_path)

    def save_config(self):
        try:
            for key, var in self.entries.items():
                val = var.get()
                if key == "ray_chunk_size":
                    self.config[key] = int(val)
                else:
                    self.config[key] = float(val)
            self.config["analysis_mode"] = self.mode_var.get()
            with open(self.config_path, "w", encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
            logging.info("参数已保存到 config.json")
        except ValueError:
            logging.error("参数保存失败：请确保填入的都是数字")

    def start_check_thread(self):
        stl_path = self.file_path_var.get()
        if not stl_path or not os.path.exists(stl_path):
            logging.error("请先选择正确的 STL 文件")
            return
        self.save_config()
        self.run_btn.config(state=tk.DISABLED)
        self.view_btn.config(state=tk.DISABLED)
        self.progress.start(10)
        self.log_text.configure(state='normal')
        self.log_text.delete(1.0, tk.END)
        self.log_text.configure(state='disabled')
        logging.info("=" * 45)
        logging.info("开始检测流程...")
        logging.info("=" * 45)
        threading.Thread(target=self._run_check_task, args=(stl_path,), daemon=True).start()

    def _run_check_task(self, stl_path):
        try:
            checker = FlowChannelChecker(self.config_path)
            results = checker.run_check(stl_path)
            self._last_checker = checker
            self._last_results = results
            self.root.after(0, self._on_check_complete)
        except Exception as e:
            logging.error("运行过程中发生错误: %s", e)
            self.root.after(0, lambda: self.progress.stop())
            self.root.after(0, lambda: self.run_btn.config(state=tk.NORMAL))

    def _on_check_complete(self):
        self.progress.stop()
        self.run_btn.config(state=tk.NORMAL)
        self.view_btn.config(state=tk.NORMAL)
        results = self._last_results
        if results is None:
            return
        logging.info("=" * 45)
        logging.info("检测任务完成！")
        if results["min_thickness"] is not None:
            logging.info("整体最小壁厚: %.3f mm", results['min_thickness'])
        if results["mean_thickness"] is not None:
            logging.info("整体平均壁厚: %.3f mm", results['mean_thickness'])
        logging.info("有效薄壁区域: %d 个（共 %d 个面片）",
                     results['thin_region_count'], results['thin_face_count'])
        logging.info("模型状态: 水密=%s, 腔体数=%d",
                     "是" if results['is_watertight'] else "否", results['cavity_count'])
        logging.info("窜腔检测: %d 个风险 / %d 对腔体",
                     results['cross_leak_risk_count'], results['cross_leak_total_pairs'])
        for item in results.get('cross_leak_details', []):
            if item['risk_level'] != "安全":
                logging.info("  腔体#%d <-> #%d: %.3f mm [%s]",
                             item['cavity_a'], item['cavity_b'],
                             item['min_distance_mm'], item['risk_level'])
        logging.info("=" * 45)
        logging.info("点击 [查看3D结果] 按钮打开交互式可视化窗口")

    def show_3d_result(self):
        checker = self._last_checker
        if checker is None or checker.mesh is None:
            logging.warning("没有可用的检测结果")
            return
        logging.info("正在启动 3D 可视化窗口...")
        thin_mesh = checker._build_thin_wall_mesh()
        checker.show_interactive_window(thin_mesh)


if __name__ == "__main__":
    root = tk.Tk()
    app = SLMCheckerGUI(root)
    root.mainloop()