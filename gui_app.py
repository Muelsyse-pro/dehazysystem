import sys
import os
import yaml
import argparse
import time
import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# === 导入学术指标计算和报告导出依赖 ===
import math
import csv

try:
    from skimage.metrics import structural_similarity as compare_ssim

    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# === 导入数据库与加密依赖 ===
import sqlite3
import hashlib

# ==========================================

# ==========================================
# 1. 环境与路径配置
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                                 QPushButton, QLabel, QFileDialog, QCheckBox, QProgressBar, QMessageBox,
                                 QSplitter, QComboBox, QDialog, QLineEdit, QGroupBox, QSlider,
                                 QTabWidget, QListWidget, QFrame, QStackedWidget, QRadioButton,
                                 QButtonGroup, QScrollArea, QListWidgetItem, QAbstractItemView, QGridLayout)
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QRect, QSize, QPointF
    from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont, QIcon, QBrush, QPainterPath
except ImportError:
    print("请先安装 PyQt5: pip install PyQt5")
    sys.exit(1)

# 尝试导入模型
try:
    from models.ddm import DenoisingDiffusion
    from models.restoration import DiffusiveRestoration
except ImportError:
    pass


# ==========================================
# 数据库管理模块 (新增数据看板统计)
# ==========================================
class DBManager:
    """轻量级 SQLite 数据库管理器，用于用户鉴权与历史记录持久化"""

    def __init__(self, db_path="app_data.db"):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('''CREATE TABLE IF NOT EXISTS users
                         (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                          username TEXT UNIQUE, 
                          password_hash TEXT)''')
            c.execute('''CREATE TABLE IF NOT EXISTS history
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          user_id INTEGER,
                          orig_path TEXT,
                          res_path TEXT,
                          description TEXT,
                          timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
            # [新增] 专门用于数据看板的分析表
            c.execute('''CREATE TABLE IF NOT EXISTS analytics
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          user_id INTEGER,
                          resolution TEXT,
                          time_cost REAL,
                          psnr REAL,
                          ssim REAL,
                          timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
            conn.commit()

    def hash_password(self, password):
        return hashlib.sha256(password.encode('utf-8')).hexdigest()

    def register(self, username, password):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            try:
                c.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                          (username, self.hash_password(password)))
                conn.commit()
                return True, "注册成功！请登录。"
            except sqlite3.IntegrityError:
                return False, "用户名已存在！"

    def login(self, username, password):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("SELECT id FROM users WHERE username=? AND password_hash=?",
                      (username, self.hash_password(password)))
            row = c.fetchone()
            if row:
                return True, row[0]
            return False, None

    def add_history(self, user_id, orig_path, res_path, desc):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("INSERT INTO history (user_id, orig_path, res_path, description) VALUES (?, ?, ?, ?)",
                      (user_id, orig_path, res_path, desc))
            conn.commit()

    def get_history(self, user_id):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("SELECT orig_path, res_path, description FROM history WHERE user_id=? ORDER BY id ASC",
                      (user_id,))
            return c.fetchall()

    # --- [新增] 数据看板相关操作 ---
    def add_analytics(self, user_id, resolution, time_cost, psnr, ssim):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("INSERT INTO analytics (user_id, resolution, time_cost, psnr, ssim) VALUES (?, ?, ?, ?, ?)",
                      (user_id, resolution, time_cost, psnr, ssim))
            conn.commit()

    def get_dashboard_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            # 获取全局四大核心指标
            c.execute("SELECT COUNT(*), AVG(time_cost), AVG(psnr), AVG(ssim) FROM analytics")
            row = c.fetchone()
            # 获取分辨率分布统计
            c.execute("SELECT resolution, COUNT(*) FROM analytics GROUP BY resolution ORDER BY COUNT(*) DESC")
            res_dist = c.fetchall()
            return row, res_dist


db = DBManager()


# ==========================================
# 2. 弹窗类 (登录、直方图、雾气分布图)
# ==========================================
class LoginDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("系统登录 - 图像去雾系统")
        self.setFixedSize(450, 300)

        self.user_id = None
        self.username = None

        self.setStyleSheet("""
            QDialog { background-color: #f5f5f5; }
            QLineEdit { padding: 10px; border: 1px solid #ccc; border-radius: 5px; font-size: 16px; }
            QPushButton { padding: 10px; border-radius: 5px; font-size: 16px; font-weight: bold; }
            QLabel { font-size: 16px; color: #333; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 30, 40, 30)
        layout.setSpacing(20)

        title = QLabel("图像去雾系统")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: bold; color: #0078d7; margin-bottom: 10px;")
        layout.addWidget(title)

        self.user_edit = QLineEdit()
        self.user_edit.setPlaceholderText("请输入账号")
        self.user_edit.setToolTip("请输入您的系统注册账号。初次使用请先点击下方注册。")
        layout.addWidget(self.user_edit)

        self.pass_edit = QLineEdit()
        self.pass_edit.setPlaceholderText("请输入密码")
        self.pass_edit.setEchoMode(QLineEdit.Password)
        self.pass_edit.setToolTip("请输入与账号匹配的登录密码。")
        layout.addWidget(self.pass_edit)

        btn_layout = QHBoxLayout()
        self.btn_login = QPushButton("登 录")
        self.btn_login.clicked.connect(self.check_login)
        self.btn_login.setStyleSheet("background-color: #0078d7; color: white;")

        self.btn_register = QPushButton("注 册")
        self.btn_register.clicked.connect(self.check_register)
        self.btn_register.setStyleSheet("background-color: #28a745; color: white;")

        self.btn_cancel = QPushButton("退 出")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_cancel.setStyleSheet("background-color: #e0e0e0; color: #333;")

        btn_layout.addWidget(self.btn_login)
        btn_layout.addWidget(self.btn_register)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def check_login(self):
        user = self.user_edit.text().strip()
        pwd = self.pass_edit.text().strip()
        if not user or not pwd:
            return QMessageBox.warning(self, "提示", "账号密码不能为空！")

        success, uid = db.login(user, pwd)
        if success:
            self.user_id = uid
            self.username = user
            self.accept()
        else:
            QMessageBox.warning(self, "登录失败", "账号或密码错误！")

    def check_register(self):
        user = self.user_edit.text().strip()
        pwd = self.pass_edit.text().strip()
        if not user or not pwd:
            return QMessageBox.warning(self, "提示", "账号密码不能为空！")

        success, msg = db.register(user, pwd)
        if success:
            QMessageBox.information(self, "注册成功", msg)
        else:
            QMessageBox.warning(self, "注册失败", msg)


class HistogramDialog(QDialog):
    def __init__(self, orig_pil, res_pil):
        super().__init__()
        self.setWindowTitle("灰度直方图对比 (左: 原图 | 右: 去雾结果)")
        self.setFixedSize(700, 350)
        self.setWindowFlags(self.windowFlags() | Qt.WindowContextHelpButtonHint)
        help_text = (
            "<b>【灰度直方图】</b><br>"
            "1. <b>原图</b>由于雾气遮挡，像素分布往往集中在中间狭窄区域，缺乏纯黑和纯白。<br>"
            "2. <b>去雾后</b>的直方图分布被“拉伸”并覆盖到两端，动态范围扩大，暗部细节和亮部通透感增强。"
        )
        self.setWhatsThis(help_text)

        orig_gray = np.array(orig_pil.convert("L"))
        res_gray = np.array(res_pil.convert("L"))
        self.h_orig, _ = np.histogram(orig_gray, bins=256, range=(0, 256))
        self.h_res, _ = np.histogram(res_gray, bins=256, range=(0, 256))
        self.max_orig = max(self.h_orig.max(), 1)
        self.max_res = max(self.h_res.max(), 1)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e1e1e"))
        w = self.width() // 2
        h = self.height() - 50
        p.setPen(QColor(150, 150, 150))
        for i in range(256):
            val = int((self.h_orig[i] / self.max_orig) * h)
            x = int((i / 256) * w)
            p.drawLine(x, h + 25, x, h + 25 - val)
        p.setPen(QPen(Qt.white, 2, Qt.DashLine))
        p.drawLine(w, 0, w, self.height())
        p.translate(w, 0)
        p.setPen(QColor(0, 150, 255))
        for i in range(256):
            val = int((self.h_res[i] / self.max_res) * h)
            x = int((i / 256) * w)
            p.drawLine(x, h + 25, x, h + 25 - val)
        p.resetTransform()
        p.setPen(Qt.white)
        p.drawText(10, 20, "原始有雾图像")
        p.drawText(w + 10, 20, "去雾处理后图像")


class HazeMapDialog(QDialog):
    def __init__(self, orig_pil):
        super().__init__()
        self.setWindowTitle("物理深度与雾气浓度热力图")
        self.setFixedSize(640, 480)
        self.setWindowFlags(self.windowFlags() | Qt.WindowContextHelpButtonHint)
        help_text = (
            "<b>【雾气浓度热力图原理】</b><br>"
            "基于何恺明博士经典的<b>暗通道先验 (Dark Channel Prior)</b>理论计算得出。<br>"
            "通过提取RGB通道的极小值，能够近似反映大气散射光在三维空间中的累积程度。<br><br>"
            "<font color='red'><b>红色区域：</b></font>雾气最浓、物理距离最远的区域。<br>"
            "<font color='blue'><b>蓝色区域：</b></font>几乎无雾、距离镜头最近的区域。"
        )
        self.setWhatsThis(help_text)
        self.setToolTip("点击右上角 [?] 查看学术原理说明。")

        layout = QVBoxLayout(self)

        img_np = np.array(orig_pil)
        dark_channel = np.min(img_np, axis=2).astype(np.float32)

        dc_min, dc_max = dark_channel.min(), dark_channel.max()
        if dc_max > dc_min:
            gray_norm = (dark_channel - dc_min) / (dc_max - dc_min)
        else:
            gray_norm = dark_channel / 255.0

        r = np.clip(1.5 - np.abs(2 * gray_norm - 1.5), 0, 1)
        g = np.clip(1.5 - np.abs(2 * gray_norm - 1.0), 0, 1)
        b = np.clip(1.5 - np.abs(2 * gray_norm - 0.5), 0, 1)

        heatmap = np.stack([r, g, b], axis=2) * 255
        heatmap_uint8 = heatmap.astype(np.uint8)

        h, w, _ = heatmap_uint8.shape
        qim = QImage(heatmap_uint8.tobytes(), w, h, w * 3, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qim)

        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        label.setPixmap(pixmap.scaled(600, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(label)

        tip = QLabel("🔥 红色区域：雾气浓 / 景深远 ｜ ❄️ 蓝色区域：无雾 / 距离近")
        tip.setAlignment(Qt.AlignCenter)
        tip.setStyleSheet("font-weight: bold; color: #444; font-size: 14px;")
        layout.addWidget(tip)


# ==========================================
# 3. 辅助类与配置
# ==========================================
def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            setattr(namespace, key, dict2namespace(value))
        else:
            setattr(namespace, key, value)
    return namespace


class Args:
    def __init__(self):
        self.resume = "checkpoints/final_weight.pth"
        self.grid_r = 16
        self.sampling_timesteps = 25
        self.test_set = "rainfog"
        self.image_folder = "results/"
        self.seed = 61


# ==========================================
# 4. 核心视图组件
# ==========================================
class BeforeAfterWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixmap_orig = None
        self.pixmap_processed = None
        self.split_pos = 0.5
        self.is_dragging = False
        self.setMouseTracking(True)
        self.setStyleSheet("background-color: #222;")

    def set_images(self, pil_orig, pil_processed):
        if pil_orig: self.pixmap_orig = self.pil2pixmap(pil_orig)
        if pil_processed: self.pixmap_processed = self.pil2pixmap(pil_processed)
        if pil_orig and not pil_processed: self.pixmap_processed = None
        self.update()

    def pil2pixmap(self, pil_img):
        im_data = pil_img.convert("RGBA").tobytes("raw", "RGBA")
        qim = QImage(im_data, pil_img.size[0], pil_img.size[1], QImage.Format_RGBA8888).copy()
        return QPixmap.fromImage(qim)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#222"))
        if not self.pixmap_orig:
            painter.setPen(Qt.gray)
            painter.drawText(self.rect(), Qt.AlignCenter, "请加载图片")
            return

        w_widget, h_widget = self.width(), self.height()
        w_img, h_img = self.pixmap_orig.width(), self.pixmap_orig.height()
        scale = min(w_widget / w_img, h_widget / h_img)
        draw_w, draw_h = int(w_img * scale), int(h_img * scale)
        start_x, start_y = (w_widget - draw_w) // 2, (h_widget - draw_h) // 2
        painter.drawPixmap(QRect(start_x, start_y, draw_w, draw_h), self.pixmap_orig)

        if self.pixmap_processed:
            split_x_global = int(start_x + draw_w * self.split_pos)
            source_x = int(w_img * self.split_pos)
            src_rect = QRect(source_x, 0, w_img - source_x, h_img)
            dst_rect = QRect(split_x_global, start_y, draw_w - int(draw_w * self.split_pos), draw_h)
            painter.drawPixmap(dst_rect, self.pixmap_processed, src_rect)

            pen = QPen(Qt.white, 2)
            painter.setPen(pen)
            painter.drawLine(split_x_global, start_y, split_x_global, start_y + draw_h)
            painter.setPen(QColor(255, 255, 0, 200))
            painter.drawText(start_x + 10, start_y + 30, "Original")
            painter.drawText(start_x + draw_w - 60, start_y + 30, "Result")

    def mousePressEvent(self, event):
        self.is_dragging = True
        self.update_split(event.pos())

    def mouseMoveEvent(self, event):
        if self.is_dragging: self.update_split(event.pos())

    def mouseReleaseEvent(self, event):
        self.is_dragging = False

    def update_split(self, pos):
        self.split_pos = max(0.0, min(1.0, pos.x() / self.width()))
        self.update()


class SyncImageWidget(QWidget):
    view_changed = pyqtSignal(float, float, float)

    def __init__(self, title):
        super().__init__()
        self.pixmap = None
        self.title = title
        self.scale_factor = 1.0
        self.center_x = 0.5
        self.center_y = 0.5
        self.last_mouse_pos = QPointF()

        self.mode = 'pan'
        self.is_drawing_roi = False
        self.roi_start = (0, 0)
        self.roi_rect = None
        self.is_panning = False

        self.show_loupe = False
        self.loupe_pos = QPointF()

        self.setStyleSheet("background-color: #111;")
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_Hover)

    def set_image(self, pil_img):
        if pil_img:
            im_data = pil_img.convert("RGBA").tobytes("raw", "RGBA")
            qim = QImage(im_data, pil_img.size[0], pil_img.size[1], QImage.Format_RGBA8888).copy()
            self.pixmap = QPixmap.fromImage(qim)
            self.reset_view()
            self.roi_rect = None
        else:
            self.pixmap = None
        self.update()

    def reset_view(self):
        self.scale_factor = 1.0
        self.center_x = 0.5
        self.center_y = 0.5
        self.update()

    def set_view(self, scale, cx, cy):
        self.scale_factor = scale
        self.center_x = cx
        self.center_y = cy
        self.update()

    def _get_draw_params(self):
        if not self.pixmap: return None
        w, h = self.width(), self.height()
        img_w, img_h = self.pixmap.width(), self.pixmap.height()
        base_scale = min(w / img_w, h / img_h) * 0.9
        current_scale = base_scale * self.scale_factor
        offset_x = (w / 2) - (img_w * current_scale * self.center_x)
        offset_y = (h / 2) - (img_h * current_scale * self.center_y)
        return current_scale, offset_x, offset_y

    def map_to_img(self, pos):
        params = self._get_draw_params()
        if not params: return 0, 0
        current_scale, offset_x, offset_y = params
        img_w, img_h = self.pixmap.width(), self.pixmap.height()
        ix = (pos.x() - offset_x) / current_scale
        iy = (pos.y() - offset_y) / current_scale
        return int(max(0, min(img_w, ix))), int(max(0, min(img_h, iy)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#111"))
        painter.setPen(Qt.gray)
        painter.drawText(10, 20, self.title)

        if not self.pixmap:
            painter.setPen(Qt.darkGray)
            painter.drawText(self.rect(), Qt.AlignCenter, "等待图像...")
            return

        params = self._get_draw_params()
        if not params: return
        current_scale, offset_x, offset_y = params
        img_w, img_h = self.pixmap.width(), self.pixmap.height()
        draw_w = img_w * current_scale
        draw_h = img_h * current_scale

        target_rect = QRect(int(offset_x), int(offset_y), int(draw_w), int(draw_h))
        painter.drawPixmap(target_rect, self.pixmap)

        if self.roi_rect:
            rx, ry, rw, rh = self.roi_rect
            sx = offset_x + rx * current_scale
            sy = offset_y + ry * current_scale
            sw = rw * current_scale
            sh = rh * current_scale
            painter.setPen(QPen(QColor(0, 255, 0), 2, Qt.DashLine))
            painter.drawRect(int(sx), int(sy), int(sw), int(sh))
            painter.fillRect(int(sx), int(sy), int(sw), int(sh), QColor(0, 255, 0, 30))

        if self.show_loupe and self.rect().contains(self.loupe_pos.toPoint()):
            painter.save()
            loupe_radius = 80
            zoom_factor = 2.5

            path = QPainterPath()
            path.addEllipse(self.loupe_pos, loupe_radius, loupe_radius)
            painter.setClipPath(path)

            ix, iy = self.map_to_img(self.loupe_pos)
            loupe_scale = current_scale * zoom_factor

            new_offset_x = self.loupe_pos.x() - ix * loupe_scale
            new_offset_y = self.loupe_pos.y() - iy * loupe_scale
            l_draw_w = img_w * loupe_scale
            l_draw_h = img_h * loupe_scale

            painter.drawPixmap(QRect(int(new_offset_x), int(new_offset_y), int(l_draw_w), int(l_draw_h)), self.pixmap)

            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 220), 3))
            painter.drawEllipse(self.loupe_pos, loupe_radius, loupe_radius)
            painter.setPen(QPen(QColor(255, 0, 0, 150), 1))
            lx, ly = int(self.loupe_pos.x()), int(self.loupe_pos.y())
            painter.drawLine(lx - 10, ly, lx + 10, ly)
            painter.drawLine(lx, ly - 10, lx, ly + 10)

        painter.setPen(QPen(QColor(50, 50, 50), 1))
        painter.drawRect(0, 0, self.width() - 1, self.height() - 1)

    def wheelEvent(self, event):
        angle = event.angleDelta().y()
        zoom_speed = 0.1
        if angle > 0:
            self.scale_factor *= (1 + zoom_speed)
        else:
            self.scale_factor *= (1 - zoom_speed)
        self.scale_factor = max(0.5, self.scale_factor)
        self.update()
        self.view_changed.emit(self.scale_factor, self.center_x, self.center_y)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.mode == 'roi':
                self.is_drawing_roi = True
                self.roi_start = self.map_to_img(event.pos())
                self.roi_rect = (self.roi_start[0], self.roi_start[1], 0, 0)
            else:
                self.is_panning = True
                self.last_mouse_pos = event.localPos()
        elif event.button() == Qt.RightButton and self.mode == 'roi':
            self.roi_rect = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.show_loupe:
            self.loupe_pos = event.localPos()
            self.update()

        if self.is_drawing_roi:
            curr = self.map_to_img(event.pos())
            x = min(self.roi_start[0], curr[0])
            y = min(self.roi_start[1], curr[1])
            w = abs(curr[0] - self.roi_start[0])
            h = abs(curr[1] - self.roi_start[1])
            self.roi_rect = (x, y, w, h)
            self.update()
        elif self.is_panning and self.pixmap:
            delta = event.localPos() - self.last_mouse_pos
            self.last_mouse_pos = event.localPos()
            params = self._get_draw_params()
            if not params: return
            draw_w = self.pixmap.width() * params[0]
            draw_h = self.pixmap.height() * params[0]
            self.center_x -= delta.x() / draw_w
            self.center_y -= delta.y() / draw_h
            self.center_x = max(0.0, min(1.0, self.center_x))
            self.center_y = max(0.0, min(1.0, self.center_y))
            self.update()
            self.view_changed.emit(self.scale_factor, self.center_x, self.center_y)

    def mouseReleaseEvent(self, event):
        self.is_panning = False
        if self.is_drawing_roi:
            self.is_drawing_roi = False
            if self.roi_rect and (self.roi_rect[2] < 10 or self.roi_rect[3] < 10):
                self.roi_rect = None
            self.update()


class SideBySideContainer(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setSpacing(2)
        layout.setContentsMargins(0, 0, 0, 0)
        self.left_view = SyncImageWidget("Original")
        self.right_view = SyncImageWidget("Result")
        layout.addWidget(self.left_view)
        layout.addWidget(self.right_view)
        self.left_view.view_changed.connect(self.right_view.set_view)
        self.right_view.view_changed.connect(self.left_view.set_view)

    def set_images(self, pil_orig, pil_processed):
        self.left_view.set_image(pil_orig)
        self.right_view.set_image(pil_processed)
        if pil_orig and not pil_processed:
            self.left_view.reset_view()
            self.right_view.reset_view()


# ==========================================
# 5. 逻辑处理
# ==========================================
class ImageUtils:
    @staticmethod
    def calc_psnr_ssim(img_pil, gt_pil):
        try:
            if img_pil.size != gt_pil.size:
                gt_pil = gt_pil.resize(img_pil.size, Image.LANCZOS)
            img_np = np.array(img_pil).astype(np.float32)
            gt_np = np.array(gt_pil).astype(np.float32)
            mse = np.mean((img_np - gt_np) ** 2)
            psnr = 100.0 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))
            ssim_val = -1.0
            if HAS_SKIMAGE:
                ssim_val = compare_ssim(gt_np, img_np, channel_axis=2, data_range=255.0)
            return psnr, ssim_val
        except:
            return 0.0, 0.0

    @staticmethod
    def get_file_info(path):
        try:
            info = {}
            img = Image.open(path)
            info['filename'] = os.path.basename(path)
            info['resolution'] = f"{img.width} x {img.height}"
            size_bytes = os.path.getsize(path)
            info[
                'filesize'] = f"{size_bytes / 1024:.1f} KB" if size_bytes < 1024 ** 2 else f"{size_bytes / 1024 ** 2:.2f} MB"
            return info
        except:
            return None

    @staticmethod
    def auto_enhance(pil_img):
        img_np = np.array(pil_img).astype(np.float32) / 255.0
        p_low, p_high = np.percentile(img_np, (1.0, 99.0))
        if p_high > p_low:
            img_np = (img_np - p_low) / (p_high - p_low)
            img_np = np.clip(img_np, 0.0, 1.0)
        gray = np.mean(img_np, axis=2)
        mean_lum = np.mean(gray)
        target_lum = 0.55
        if mean_lum < target_lum and mean_lum > 0.05:
            gamma = np.log(target_lum) / np.log(mean_lum)
            gamma = np.clip(gamma, 0.4, 1.0)
            img_np = np.power(img_np, gamma)
        img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        res_pil = Image.fromarray(img_np)
        res_pil = ImageEnhance.Color(res_pil).enhance(1.25)
        res_pil = ImageEnhance.Contrast(res_pil).enhance(1.05)
        return res_pil

    @staticmethod
    def apply_color_balance(img_np, temp, tint):
        img_np = img_np.astype(np.float32)
        img_np[:, :, 0] += temp * 1.5
        img_np[:, :, 2] -= temp * 1.5
        img_np[:, :, 1] -= tint * 1.5
        return np.clip(img_np, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_effects(pil_img, brightness=0, contrast=0, sharpness=0, negative_strength=0, apply_auto_light=False,
                      temp=0, tint=0):
        res = pil_img.copy()

        if apply_auto_light:
            res = ImageUtils.auto_enhance(res)

        if temp != 0 or tint != 0:
            img_np = np.array(res)
            img_np = ImageUtils.apply_color_balance(img_np, temp, tint)
            res = Image.fromarray(img_np)

        if brightness != 0:
            res = ImageEnhance.Brightness(res).enhance(1.0 + brightness / 100.0)
        if contrast != 0:
            res = ImageEnhance.Contrast(res).enhance(1.0 + contrast / 100.0)
        if sharpness > 0:
            res = ImageEnhance.Sharpness(res).enhance(1.0 + sharpness / 20.0)
        if negative_strength > 0:
            try:
                inverted = ImageOps.invert(res.convert('RGB'))
                alpha = negative_strength / 100.0
                res = Image.blend(res, inverted, alpha)
            except:
                pass
        return res


class InferenceThread(QThread):
    finished_signal = pyqtSignal(object)
    log_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, img_input, target_size_int, ddim_steps, device, diffusion, restoration, config, args):
        super().__init__()
        self.img_input = img_input
        self.target_size = target_size_int
        self.ddim_steps = ddim_steps
        self.device = device
        self.diffusion = diffusion
        self.model = restoration
        self.config = config
        self.args = args

    def run(self):
        try:
            if torch.cuda.is_available(): torch.cuda.empty_cache()

            if isinstance(self.img_input, str):
                original_pil = Image.open(self.img_input).convert("RGB")
            else:
                original_pil = self.img_input.convert("RGB")

            w_orig, h_orig = original_pil.size
            self.args.sampling_timesteps = self.ddim_steps

            current_target = self.target_size
            pad_w, pad_h = 0, 0

            if current_target == 0:
                pad_w = (16 - w_orig % 16) % 16
                pad_h = (16 - h_orig % 16) % 16
                img_process = original_pil
            else:
                scale = min(current_target / w_orig, current_target / h_orig, 1.0)
                new_w = int((w_orig * scale) // 16) * 16
                new_h = int((h_orig * scale) // 16) * 16
                new_w, new_h = max(new_w, 32), max(new_h, 32)
                img_process = original_pil.resize((new_w, new_h), Image.LANCZOS)

            img_tensor = T.ToTensor()(img_process).to(self.device)
            img_tensor = 2 * img_tensor - 1.0
            img_tensor = img_tensor.unsqueeze(0)

            if current_target == 0 and (pad_w > 0 or pad_h > 0):
                import torch.nn.functional as F
                img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='replicate')

            p_size = self.config.data.image_size
            h_list, w_list = self.model.overlapping_grid_indices(img_tensor, output_size=p_size, r=self.args.grid_r)
            corners = [(i, j) for i in h_list for j in w_list]

            self.log_signal.emit(f"🧩 计算中... (区块:{len(corners)})")

            x = torch.randn(img_tensor.size(), device=self.device)
            with torch.no_grad():
                output = self.diffusion.sample_image(img_tensor, x, patch_locs=corners, patch_size=p_size)

            output = (output + 1.0) / 2.0
            output = torch.clamp(output, 0.0, 1.0)

            if current_target == 0:
                if pad_w > 0 or pad_h > 0:
                    output = output[:, :, :h_orig, :w_orig]
                result_final = T.ToPILImage()(output.squeeze().cpu())
            else:
                result_small = T.ToPILImage()(output.squeeze().cpu())
                result_final = result_small.resize((w_orig, h_orig), Image.LANCZOS)

            self.finished_signal.emit(result_final)

        except Exception as e:
            self.error_signal.emit(str(e))


class BatchInferenceThread(QThread):
    progress_signal = pyqtSignal(int, int, str)
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, user_id, file_list, save_dir, target_size, steps, device, diffusion, model, config, args,
                 apply_auto_light=True):
        super().__init__()
        self.user_id = user_id
        self.file_list = file_list
        self.save_dir = save_dir
        self.target_size = target_size
        self.steps = steps
        self.device = device
        self.diffusion = diffusion
        self.model = model
        self.config = config
        self.args = args
        self.is_running = True
        self.apply_auto_light = apply_auto_light
        self.report_data = [["文件名", "分辨率", "耗时(秒)", "处理状态"]]

    def stop(self):
        self.is_running = False

    def run(self):
        total = len(self.file_list)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        for i, path in enumerate(self.file_list):
            if not self.is_running: break
            t_start = time.time()
            fname = os.path.basename(path)
            res_str = ""

            try:
                self.log_signal.emit(f"正在处理 [{i + 1}/{total}]: {fname}")
                original_pil = Image.open(path).convert("RGB")
                w, h = original_pil.size
                res_str = f"{w}x{h}"

                pad_w, pad_h = 0, 0
                if self.target_size == 0:
                    pad_w = (16 - w % 16) % 16
                    pad_h = (16 - h % 16) % 16
                    img_proc = original_pil
                else:
                    scale = min(self.target_size / w, self.target_size / h, 1.0)
                    new_w = int((w * scale) // 16) * 16
                    new_h = int((h * scale) // 16) * 16
                    new_w, new_h = max(new_w, 32), max(new_h, 32)
                    img_proc = original_pil.resize((new_w, new_h), Image.LANCZOS)

                img_tensor = T.ToTensor()(img_proc).to(self.device)
                img_tensor = 2 * img_tensor - 1.0
                img_tensor = img_tensor.unsqueeze(0)

                if self.target_size == 0 and (pad_w > 0 or pad_h > 0):
                    import torch.nn.functional as F
                    img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='replicate')

                p_size = self.config.data.image_size
                h_list, w_list = self.model.overlapping_grid_indices(img_tensor, output_size=p_size, r=self.args.grid_r)
                corners = [(x, y) for x in h_list for y in w_list]

                x = torch.randn(img_tensor.size(), device=self.device)
                self.args.sampling_timesteps = self.steps

                with torch.no_grad():
                    out = self.diffusion.sample_image(img_tensor, x, patch_locs=corners, patch_size=p_size)

                out = (out + 1.0) / 2.0
                out = torch.clamp(out, 0.0, 1.0)

                if self.target_size == 0:
                    if pad_w > 0 or pad_h > 0:
                        out = out[:, :, :h, :w]
                    res_pil = T.ToPILImage()(out.squeeze().cpu())
                else:
                    res_pil = T.ToPILImage()(out.squeeze().cpu())
                    res_pil = res_pil.resize((w, h), Image.LANCZOS)

                if self.apply_auto_light:
                    res_pil = ImageUtils.auto_enhance(res_pil)

                name, ext = os.path.splitext(fname)
                save_name = f"{name}_dehazed{ext}"
                save_path = os.path.join(self.save_dir, save_name)
                res_pil.save(save_path)

                self.progress_signal.emit(i + 1, total, fname)
                status = "成功"

                # --- 后台记录看板统计 ---
                t_cost = time.time() - t_start
                if self.user_id:
                    db.add_analytics(self.user_id, res_str, t_cost, 0.0, 0.0)

            except Exception as e:
                self.log_signal.emit(f"❌ 错误 {fname}: {str(e)}")
                status = f"失败: {str(e)}"

            if status != "成功":
                t_cost = time.time() - t_start
            self.report_data.append([fname, res_str, f"{t_cost:.2f}", status])

        try:
            report_path = os.path.join(self.save_dir, "batch_report.csv")
            with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerows(self.report_data)
            self.log_signal.emit(f"✅ 处理完成，报告保存至: batch_report.csv")
        except:
            pass
        self.finished_signal.emit()


# ==========================================
# 7. 主程序界面
# ==========================================
class DehazeApp(QMainWindow):
    def __init__(self, user_id=None, username=None):
        super().__init__()
        self.user_id = user_id
        self.username = username

        title_suffix = f" - [当前用户: {username}]" if username else ""
        self.setWindowTitle(f"图像去雾系统 {title_suffix}")
        self.resize(1350, 850)
        self.setAcceptDrops(True)

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.args = Args()
        self.config = None
        self.diffusion = None
        self.model = None

        self.current_raw_result = None
        self.current_orig_img = None
        self.current_img_path = None
        self.gt_img_pil = None
        self.history_data = []

        self.single_start_time = 0.0
        self.sim_timer = QTimer(self)
        self.sim_timer.timeout.connect(self.update_sim_progress)
        self.sim_progress_val = 0.0

        self.init_ui()
        self.load_user_history()
        QTimer.singleShot(100, self.delayed_init)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        self.tabs = QTabWidget()
        self.tab_single = QWidget()
        self.tab_batch = QWidget()

        self.tabs.addTab(self.tab_single, "🖼️ 单图精修")
        self.tabs.addTab(self.tab_batch, "📚 批量处理")

        # [新增] 管理员专属数据看板
        if self.username == "admin":
            self.tab_dashboard = QWidget()
            self.tabs.addTab(self.tab_dashboard, "📊 数据统计看板")
            self.setup_dashboard_tab()

        self.setup_single_tab()
        self.setup_batch_tab()

        main_layout.addWidget(self.tabs)
        self.status_bar = QLabel("系统初始化中...")
        main_layout.addWidget(self.status_bar)

    def setup_single_tab(self):
        layout = QHBoxLayout(self.tab_single)

        scroll_area = QScrollArea()
        scroll_area.setFixedWidth(360)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)

        scroll_area.setStyleSheet("""
            QScrollBar:vertical {
                border: none;
                background: #e0e0e0;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background: #a0a0a0;
                min-height: 30px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical:hover {
                background: #808080;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }

            QScrollBar:horizontal {
                border: none;
                background: #e0e0e0;
                height: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal {
                background: #a0a0a0;
                min-width: 30px;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #808080;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
            }
        """)

        left_panel = QFrame()
        left_panel.setFrameShape(QFrame.StyledPanel)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)

        # 1. 信息
        group_info = QGroupBox("📄 图像参数")
        layout_info = QVBoxLayout()
        self.lbl_filename = QLabel("文件名: -")
        self.lbl_res = QLabel("分辨率: -")
        self.lbl_size = QLabel("文件大小: -")
        for l in [self.lbl_filename, self.lbl_res, self.lbl_size]:
            l.setStyleSheet("color: #666; font-family: Consolas;")
            layout_info.addWidget(l)

        metric_layout = QHBoxLayout()
        self.lbl_psnr = QLabel("PSNR: - dB")
        self.lbl_ssim = QLabel("SSIM: -")
        self.lbl_psnr.setStyleSheet("font-weight: bold; color: #28a745;")
        self.lbl_ssim.setStyleSheet("font-weight: bold; color: #28a745;")
        metric_layout.addWidget(self.lbl_psnr)
        metric_layout.addWidget(self.lbl_ssim)

        self.btn_load_gt = QPushButton("📂 加载参考原图计算指标")
        self.btn_load_gt.clicked.connect(self.load_gt_image)
        self.btn_load_gt.setToolTip(
            "选择一张与雾图完全对应的清晰无雾图片，系统将自动计算出客观学术评价指标（PSNR与SSIM）。\n注：测试指标时请将下方特效全归零并关闭补光，选择原图分辨率！")

        layout_info.addLayout(metric_layout)
        layout_info.addWidget(self.btn_load_gt)
        group_info.setLayout(layout_info)

        # 2. 模型设置
        group_setting = QGroupBox("⚙️ 模型配置")
        layout_setting = QVBoxLayout()
        self.combo_size = QComboBox()
        self.combo_size.addItems(["极速 (256px)", "均衡 (512px)", "高清 (1024px)", "原图 (最慢)"])
        self.combo_size.setCurrentIndex(1)
        self.combo_size.setToolTip(
            "决定扩散模型处理的图像大小。越低处理越快，但高频细节可能流失；测算学术指标时必须选择【原图】。")

        self.combo_steps = QComboBox()
        self.combo_steps.addItems(["10步 (预览)", "25步 (标准)", "50步 (精细)"])
        self.combo_steps.setCurrentIndex(1)
        self.combo_steps.setToolTip("扩散模型的去噪迭代采样步数。步数越大，画面的物理结构恢复得越细腻。")

        self.chk_roi_mode = QCheckBox("🎯 开启局部 ROI 框选模式")
        self.chk_roi_mode.toggled.connect(self.toggle_roi_mode)
        self.chk_roi_mode.setStyleSheet("color: #007bff; font-weight: bold;")
        self.chk_roi_mode.setToolTip(
            "勾选后，在右侧原图区域按住鼠标左键画一个绿色选框。AI模型将只对选框区域进行加速去雾并无缝拼合。")

        self.btn_load = QPushButton("📂 打开图片")
        self.btn_load.clicked.connect(self.load_image_dialog)
        self.btn_load.setToolTip("从本地电脑中选择一张需要处理的雾天图像进行加载。")

        btn_run_layout = QHBoxLayout()
        self.btn_run = QPushButton("🚀 开始去雾")
        self.btn_run.clicked.connect(self.run_single_inference)
        self.btn_run.setStyleSheet("background-color: #0078d7; color: white; font-weight: bold; height: 30px;")
        self.btn_run.setEnabled(False)
        self.btn_run.setToolTip("启动后端的深度学习扩散模型引擎进行图像去雾推理。")

        self.btn_cancel_single = QPushButton("🛑 取消")
        self.btn_cancel_single.clicked.connect(self.cancel_single_inference)
        self.btn_cancel_single.setStyleSheet(
            "background-color: #dc3545; color: white; font-weight: bold; height: 30px;")
        self.btn_cancel_single.setEnabled(False)
        self.btn_cancel_single.setToolTip("如果认为当前任务耗时过久，可点击此按钮强行终止计算线程释放显存。")

        btn_run_layout.addWidget(self.btn_run)
        btn_run_layout.addWidget(self.btn_cancel_single)

        self.prog_single = QProgressBar()
        self.prog_single.setTextVisible(True)
        self.prog_single.setFormat("%p%")
        self.prog_single.hide()

        layout_setting.addWidget(QLabel("处理分辨率:"))
        layout_setting.addWidget(self.combo_size)
        layout_setting.addWidget(QLabel("采样步数:"))
        layout_setting.addWidget(self.combo_steps)
        layout_setting.addWidget(self.chk_roi_mode)
        layout_setting.addWidget(self.btn_load)
        layout_setting.addLayout(btn_run_layout)
        layout_setting.addWidget(self.prog_single)
        group_setting.setLayout(layout_setting)

        # 3. 后期特效
        group_post = QGroupBox("🎨 后期调整")
        layout_post = QVBoxLayout()

        self.chk_auto_light = QCheckBox("💡 智能防变黑算法 (Auto-Light)")
        self.chk_auto_light.setChecked(True)
        self.chk_auto_light.setStyleSheet("color: #d35400; font-weight: bold;")
        self.chk_auto_light.toggled.connect(self.update_preview_effect)
        self.chk_auto_light.setToolTip(
            "自适应拉伸暗部色阶并进行Gamma校正，解决物理去雾模型剥离白色雾气后画面发黑的问题。")
        layout_post.addWidget(self.chk_auto_light)

        self.sliders = {}

        def create_slider(label, min_v, max_v, default_v, key, tooltip):
            h_lay = QHBoxLayout()
            lbl_name = QLabel(label)
            lbl_val = QLabel(str(default_v))
            lbl_val.setFixedWidth(30)
            h_lay.addWidget(lbl_name)
            h_lay.addStretch()
            h_lay.addWidget(lbl_val)
            sld = QSlider(Qt.Horizontal)
            sld.setRange(min_v, max_v)
            sld.setValue(default_v)
            sld.valueChanged.connect(lambda v: lbl_val.setText(str(v)))
            sld.valueChanged.connect(self.update_preview_effect)
            sld.setToolTip(tooltip)
            layout_post.addLayout(h_lay)
            layout_post.addWidget(sld)
            self.sliders[key] = sld

        create_slider("亮度", -50, 50, 0, "brightness", "调整图像的整体明暗程度。")
        create_slider("对比度", -50, 50, 0, "contrast", "调整图像明暗的对比程度，越大越通透，过大则会死黑/死白。")
        create_slider("色温 (冷/暖)", -50, 50, 0, "temp",
                      "向左偏蓝(冷色调)，向右偏黄(暖色调)。用于修正雾气特有的光线偏色。")
        create_slider("色调 (绿/洋红)", -50, 50, 0, "tint", "向左偏绿，向右偏洋红。精细化白平衡调节。")
        create_slider("锐化", 0, 50, 0, "sharpness", "增加图像边缘的清晰度。")
        create_slider("负片 (Invert)", 0, 100, 0, "negative", "图像反色处理强度。")

        btn_effect_tools = QHBoxLayout()
        self.btn_reset_effect = QPushButton("重置特效")
        self.btn_reset_effect.clicked.connect(self.reset_effects)
        self.btn_reset_effect.setToolTip("将所有上方滑动的修图参数一键归零。")

        self.btn_show_hist = QPushButton("📊 查看直方图")
        self.btn_show_hist.clicked.connect(self.show_histogram)
        self.btn_show_hist.setToolTip("弹出直方图对比工具，直观分析去雾前后像素动态范围的拉伸情况。")

        self.btn_show_haze = QPushButton("🌫️ 雾气热力图")
        self.btn_show_haze.clicked.connect(self.show_haze_map)
        self.btn_show_haze.setToolTip("基于暗通道先验(DCP)，可视化分析图像的物理深度和雾气浓度分布。")

        btn_effect_tools.addWidget(self.btn_reset_effect)
        btn_effect_tools.addWidget(self.btn_show_hist)
        btn_effect_tools.addWidget(self.btn_show_haze)

        layout_post.addLayout(btn_effect_tools)
        group_post.setLayout(layout_post)

        # 4. 历史记录
        group_hist = QGroupBox("📜 我的历史记录")
        layout_hist = QVBoxLayout()
        self.list_history = QListWidget()
        self.list_history.setIconSize(QSize(60, 60))
        self.list_history.itemClicked.connect(self.load_history_item)
        self.list_history.setToolTip("这里会记录您历次去雾成功的结果图，点击列表即可快速回溯对比不同的去雾效果。")
        layout_hist.addWidget(self.list_history)
        group_hist.setLayout(layout_hist)

        left_layout.addWidget(group_info)
        left_layout.addWidget(group_setting)
        left_layout.addWidget(group_post)
        left_layout.addWidget(group_hist, 1)

        self.btn_save_single = QPushButton("💾 保存当前结果")
        self.btn_save_single.clicked.connect(self.save_single_result)
        self.btn_save_single.setToolTip("将您目前看到的附加了后期调整效果的去雾图保存到本地文件夹。")
        left_layout.addWidget(self.btn_save_single)

        scroll_area.setWidget(left_panel)

        # === 右侧展示区 ===
        right_layout = QVBoxLayout()
        view_bar = QHBoxLayout()
        view_bar.addWidget(QLabel("👁️ 视图模式:"))
        self.rb_slider = QRadioButton("滑块对比")
        self.rb_slider.setToolTip("像拉帘子一样直观对比原图与去雾图。")
        self.rb_side = QRadioButton("左右并列")
        self.rb_side.setToolTip("将原图和去雾图左右并排显示。支持使用鼠标滚轮同步放大缩放。")
        self.rb_slider.setChecked(True)

        self.view_group = QButtonGroup()
        self.view_group.addButton(self.rb_slider, 0)
        self.view_group.addButton(self.rb_side, 1)
        self.view_group.buttonClicked.connect(self.switch_view_mode)

        view_bar.addWidget(self.rb_slider)
        view_bar.addWidget(self.rb_side)

        self.chk_loupe = QCheckBox("🔍 开启局部细节放大镜 (悬停查看)")
        self.chk_loupe.setStyleSheet("color: #28a745; font-weight: bold;")
        self.chk_loupe.toggled.connect(self.toggle_loupe_mode)
        self.chk_loupe.setToolTip("勾选后，鼠标悬浮在图片上会自动弹出2.5倍放大镜，用于检查扩散模型生成的极端细节。")
        view_bar.addWidget(self.chk_loupe)

        view_bar.addStretch()

        self.view_stack = QStackedWidget()
        self.widget_slider = BeforeAfterWidget()
        self.widget_side = SideBySideContainer()
        self.view_stack.addWidget(self.widget_slider)
        self.view_stack.addWidget(self.widget_side)

        right_layout.addLayout(view_bar)
        right_layout.addWidget(self.view_stack, 1)

        layout.addWidget(scroll_area)
        layout.addLayout(right_layout, 1)

    def setup_batch_tab(self):
        layout = QVBoxLayout(self.tab_batch)
        layout.setContentsMargins(20, 20, 20, 20)

        lbl_tip = QLabel("批量模式说明：将使用【单图精修】页面设置的分辨率、步数以及【防发黑算法开关】进行自动处理。")
        lbl_tip.setStyleSheet("background: #fff3cd; padding: 10px; border-radius: 5px; color: #856404;")
        layout.addWidget(lbl_tip)

        btn_bar = QHBoxLayout()
        self.btn_add_batch = QPushButton("➕ 添加图片")
        self.btn_add_batch.clicked.connect(self.add_batch_files)
        self.btn_add_batch.setMinimumHeight(40)
        self.btn_add_batch.setToolTip("支持多选并加载多张雾天图片到批量处理队列。")

        self.btn_add_folder = QPushButton("📂 添加文件夹")
        self.btn_add_folder.clicked.connect(self.add_batch_folder)
        self.btn_add_folder.setMinimumHeight(40)
        self.btn_add_folder.setToolTip("系统自动扫描并加载文件夹中所有图片。")

        self.btn_clear_batch = QPushButton("🗑️ 清空列表")
        self.btn_clear_batch.clicked.connect(lambda: self.list_batch.clear())
        self.btn_clear_batch.setMinimumHeight(40)
        self.btn_clear_batch.setToolTip("将当前下方等待处理的图片列表全部清空重置。")

        self.btn_start_batch = QPushButton("▶️ 开始批量处理")
        self.btn_start_batch.clicked.connect(self.run_batch_process)
        self.btn_start_batch.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
        self.btn_start_batch.setMinimumHeight(40)
        self.btn_start_batch.setToolTip("全自动流水线处理列表图片，完毕后在保存目录下自动生成 CSV 评估报告。")

        self.btn_cancel_batch = QPushButton("🛑 取消批量")
        self.btn_cancel_batch.clicked.connect(self.cancel_batch_process)
        self.btn_cancel_batch.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold;")
        self.btn_cancel_batch.setMinimumHeight(40)
        self.btn_cancel_batch.setEnabled(False)
        self.btn_cancel_batch.setToolTip(
            "发送中止指令。系统将在完成当前正在处理的最后一张图片后，优雅地终止后续排队任务。")

        btn_bar.addWidget(self.btn_add_batch)
        btn_bar.addWidget(self.btn_add_folder)
        btn_bar.addWidget(self.btn_clear_batch)
        btn_bar.addWidget(self.btn_start_batch)
        btn_bar.addWidget(self.btn_cancel_batch)
        layout.addLayout(btn_bar)

        self.list_batch = QListWidget()
        layout.addWidget(self.list_batch)

        prog_layout = QVBoxLayout()
        self.lbl_batch_status = QLabel("准备就绪")
        self.prog_batch = QProgressBar()
        self.prog_batch.setTextVisible(True)
        prog_layout.addWidget(self.lbl_batch_status)
        prog_layout.addWidget(self.prog_batch)
        layout.addLayout(prog_layout)

    # --- [新增] 管理员专属数据看板 ---
    def setup_dashboard_tab(self):
        layout = QVBoxLayout(self.tab_dashboard)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(20)

        header_layout = QHBoxLayout()
        title = QLabel("📈 系统运行数据看板 (管理员权限)")
        title.setStyleSheet("font-size: 24px; font-weight: bold; color: #343a40;")

        self.btn_refresh_dash = QPushButton("🔄 刷新数据")
        self.btn_refresh_dash.setFixedSize(120, 40)
        self.btn_refresh_dash.clicked.connect(self.refresh_dashboard)
        self.btn_refresh_dash.setStyleSheet(
            "background-color: #17a2b8; color: white; font-weight: bold; border-radius: 5px;")

        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.btn_refresh_dash)
        layout.addLayout(header_layout)

        # 核心指标卡片区域 (2x2)
        grid = QGridLayout()
        grid.setSpacing(20)

        def create_card(title_text):
            frame = QFrame()
            frame.setStyleSheet("QFrame { background-color: white; border-radius: 10px; border: 1px solid #dee2e6; }")
            l = QVBoxLayout(frame)
            l.setContentsMargins(20, 20, 20, 20)
            lbl_title = QLabel(title_text)
            lbl_title.setStyleSheet("font-size: 16px; color: #6c757d; border: none;")
            lbl_title.setAlignment(Qt.AlignCenter)
            lbl_val = QLabel("0")
            lbl_val.setStyleSheet("font-size: 36px; font-weight: bold; color: #007bff; border: none;")
            lbl_val.setAlignment(Qt.AlignCenter)
            l.addWidget(lbl_title)
            l.addWidget(lbl_val)
            return frame, lbl_val

        self.card_total, self.lbl_dash_total = create_card("🖼️ 累计处理图像总数 (张)")
        self.card_time, self.lbl_dash_time = create_card("⏱️ 平均去雾耗时 (秒/张)")
        self.card_psnr, self.lbl_dash_psnr = create_card("📊 全局平均 PSNR 得分 (dB)")
        self.card_ssim, self.lbl_dash_ssim = create_card("📉 全局平均 SSIM 得分")

        grid.addWidget(self.card_total, 0, 0)
        grid.addWidget(self.card_time, 0, 1)
        grid.addWidget(self.card_psnr, 1, 0)
        grid.addWidget(self.card_ssim, 1, 1)
        layout.addLayout(grid)

        # 分辨率占比图表区域
        res_group = QGroupBox("📏 各分辨率处理量分布统计")
        res_group.setStyleSheet("QGroupBox { font-size: 16px; font-weight: bold; }")
        self.res_layout = QVBoxLayout(res_group)
        self.res_layout.setContentsMargins(20, 30, 20, 20)
        self.res_layout.setSpacing(15)
        layout.addWidget(res_group)
        layout.addStretch()

        self.refresh_dashboard()

    def refresh_dashboard(self):
        if not hasattr(self, 'tab_dashboard'): return
        row, res_dist = db.get_dashboard_stats()

        total = row[0] if row[0] else 0
        avg_time = row[1] if row[1] else 0.0
        avg_psnr = row[2] if row[2] else 0.0
        avg_ssim = row[3] if row[3] else 0.0

        self.lbl_dash_total.setText(str(total))
        self.lbl_dash_time.setText(f"{avg_time:.2f} s")
        self.lbl_dash_psnr.setText(f"{avg_psnr:.2f}")
        self.lbl_dash_ssim.setText(f"{avg_ssim:.4f}")

        # 清除旧的分布图
        for i in reversed(range(self.res_layout.count())):
            widget = self.res_layout.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)

        if not res_dist:
            lbl = QLabel("暂无数据记录")
            lbl.setStyleSheet("color: #6c757d; border: none; font-weight: normal;")
            self.res_layout.addWidget(lbl)
        else:
            for res_str, count in res_dist:
                h = QHBoxLayout()
                l_name = QLabel(f"{res_str}")
                l_name.setFixedWidth(100)
                l_name.setStyleSheet("border: none; font-size: 14px; font-weight: normal;")

                bar = QProgressBar()
                bar.setMaximum(total)
                bar.setValue(count)
                bar.setFormat(f"{count} 张")
                bar.setStyleSheet("""
                    QProgressBar { border: none; background: #e9ecef; border-radius: 5px; text-align: center; color: black; font-weight: normal;} 
                    QProgressBar::chunk { background-color: #17a2b8; border-radius: 5px; }
                """)

                h.addWidget(l_name)
                h.addWidget(bar)
                w = QWidget()
                w.setStyleSheet("border: none;")
                w.setLayout(h)
                self.res_layout.addWidget(w)

    # -----------------------------

    def load_user_history(self):
        if not getattr(self, 'user_id', None): return
        records = db.get_history(self.user_id)
        for orig_path, res_path, desc in records:
            if os.path.exists(orig_path) and os.path.exists(res_path):
                try:
                    orig_pil = Image.open(orig_path).convert("RGB")
                    res_pil = Image.open(res_path).convert("RGB")

                    self.history_data.append({'orig': orig_pil, 'res': res_pil, 'desc': desc})

                    thumb = res_pil.copy()
                    thumb.thumbnail((80, 80))
                    im_data = thumb.convert("RGBA").tobytes("raw", "RGBA")
                    qim = QImage(im_data, thumb.size[0], thumb.size[1], QImage.Format_RGBA8888).copy()
                    icon = QIcon(QPixmap.fromImage(qim))

                    item = QListWidgetItem(icon, desc)
                    item.setData(Qt.UserRole, len(self.history_data) - 1)
                    self.list_history.addItem(item)
                except Exception as e:
                    print(f"无法加载历史图片: {e}")
        if self.list_history.count() > 0:
            self.list_history.scrollToBottom()

    def show_haze_map(self):
        if not self.current_orig_img:
            return QMessageBox.warning(self, "提示", "请先加载图片！")
        dlg = HazeMapDialog(self.current_orig_img)
        dlg.exec_()

    def toggle_loupe_mode(self):
        is_loupe = self.chk_loupe.isChecked()
        self.widget_side.left_view.show_loupe = is_loupe
        self.widget_side.right_view.show_loupe = is_loupe
        if is_loupe:
            self.rb_side.setChecked(True)
            self.switch_view_mode(self.rb_side)
        self.widget_side.left_view.update()
        self.widget_side.right_view.update()

    def load_gt_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择无雾参考原图 (GT)", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self.gt_img_pil = Image.open(path).convert("RGB")
            self.update_metrics()
            self.status_bar.setText("已加载参考图，指标准备就绪。")

    def update_metrics(self):
        if self.gt_img_pil and hasattr(self, 'current_final_result') and self.current_final_result:
            psnr, ssim = ImageUtils.calc_psnr_ssim(self.current_final_result, self.gt_img_pil)
            self.lbl_psnr.setText(f"PSNR: {psnr:.2f} dB")
            if ssim == -1.0:
                self.lbl_ssim.setText("SSIM: 未安装skimage库")
            else:
                self.lbl_ssim.setText(f"SSIM: {ssim:.4f}")

    def show_histogram(self):
        if not self.current_orig_img or not self.current_final_result:
            return QMessageBox.warning(self, "提示", "请先加载图片并完成去雾！")
        dlg = HistogramDialog(self.current_orig_img, self.current_final_result)
        dlg.exec_()

    def toggle_roi_mode(self):
        is_roi = self.chk_roi_mode.isChecked()
        self.widget_side.left_view.mode = 'roi' if is_roi else 'pan'
        if is_roi:
            self.rb_side.setChecked(True)
            self.switch_view_mode(self.rb_side)
            self.status_bar.setText("提示：请在左侧原图区域按住鼠标左键画框，画完后点击【开始去雾】。右键清除框选。")
        else:
            self.widget_side.left_view.roi_rect = None
            self.widget_side.left_view.update()

    def update_sim_progress(self):
        if self.sim_progress_val < 99.0:
            step = (100.0 - self.sim_progress_val) * 0.03
            self.sim_progress_val += step
            self.prog_single.setValue(int(self.sim_progress_val))

    def add_batch_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        for path in paths:
            self.list_batch.addItem(path)
        self.lbl_batch_status.setText(f"共添加 {self.list_batch.count()} 张图片")

    def add_batch_folder(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择包含图片的文件夹")
        if not dir_path: return

        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        added_count = 0
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(valid_exts):
                full_path = os.path.join(dir_path, fname)
                self.list_batch.addItem(full_path)
                added_count += 1

        self.lbl_batch_status.setText(f"已添加文件夹 {os.path.basename(dir_path)}，新增 {added_count} 张")

    def run_batch_process(self):
        count = self.list_batch.count()
        if count == 0:
            return QMessageBox.warning(self, "提示", "请先添加图片！")

        if not self.model:
            return QMessageBox.critical(self, "错误", "模型未加载！")

        save_dir = QFileDialog.getExistingDirectory(self, "选择结果保存文件夹")
        if not save_dir: return

        size_map = [256, 512, 1024, 0]
        size = size_map[self.combo_size.currentIndex()]
        steps_map = [10, 25, 50]
        steps = steps_map[self.combo_steps.currentIndex()]

        apply_light = self.chk_auto_light.isChecked()

        files = [self.list_batch.item(i).text() for i in range(count)]

        self.batch_worker = BatchInferenceThread(
            self.user_id,  # [传入用户ID以计入看板]
            files, save_dir, size, steps, self.device,
            self.diffusion, self.model, self.config, self.args,
            apply_auto_light=apply_light
        )
        self.batch_worker.progress_signal.connect(self.update_batch_progress)
        self.batch_worker.log_signal.connect(lambda s: self.lbl_batch_status.setText(s))
        self.batch_worker.finished_signal.connect(self.on_batch_finished)

        self.btn_start_batch.setEnabled(False)
        self.btn_cancel_batch.setEnabled(True)
        self.batch_worker.start()

    def cancel_batch_process(self):
        if hasattr(self, 'batch_worker') and self.batch_worker.isRunning():
            self.batch_worker.stop()
            self.btn_start_batch.setEnabled(True)
            self.btn_cancel_batch.setEnabled(False)
            self.lbl_batch_status.setText("⚠️ 批量处理已手动中止，当前图片处理完后将停止。")
            QMessageBox.information(self, "取消", "批量处理已中止。\n注意: 正在处理的最后一张图依然会保存。")

    def update_batch_progress(self, current, total, fname):
        self.prog_batch.setMaximum(total)
        self.prog_batch.setValue(current)
        self.lbl_batch_status.setText(f"正在处理 ({current}/{total}): {fname}")

    def on_batch_finished(self):
        self.btn_start_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        self.lbl_batch_status.setText("✅ 批量处理全部完成！")
        QMessageBox.information(self, "完成", "所有图片处理完毕！")
        if self.username == 'admin':
            self.refresh_dashboard()  # 自动刷新看板

    def switch_view_mode(self, btn):
        idx = self.view_group.id(btn)
        self.view_stack.setCurrentIndex(idx)
        self.update_preview_effect()

    def load_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if path: self.load_single_image(path)

    def load_single_image(self, path):
        self.current_img_path = path
        self.current_orig_img = Image.open(path).convert("RGB")
        self.current_raw_result = None
        self.current_final_result = None

        info = ImageUtils.get_file_info(path)
        if info:
            self.lbl_filename.setText(f"文件名: {info['filename']}")
            self.lbl_res.setText(f"分辨率: {info['resolution']}")
            self.lbl_size.setText(f"大小: {info['filesize']}")

        self.widget_slider.set_images(self.current_orig_img, None)
        self.widget_side.set_images(self.current_orig_img, None)
        self.btn_run.setEnabled(True)
        self.status_bar.setText(f"已加载: {os.path.basename(path)}")

    def run_single_inference(self):
        if not self.model: return QMessageBox.critical(self, "错误", "模型未加载")

        size_map = [256, 512, 1024, 0]
        size = size_map[self.combo_size.currentIndex()]
        steps_map = [10, 25, 50]
        steps = steps_map[self.combo_steps.currentIndex()]

        roi_rect = self.widget_side.left_view.roi_rect
        if self.chk_roi_mode.isChecked() and roi_rect:
            x, y, w, h = roi_rect
            process_input = self.current_orig_img.crop((x, y, x + w, y + h))
            self.status_bar.setText(f"🚀 正在处理局部区域...")
        else:
            process_input = self.current_img_path

        self.worker = InferenceThread(
            process_input, size, steps, self.device,
            self.diffusion, self.model, self.config, self.args
        )
        self.worker.log_signal.connect(self.status_bar.setText)
        self.worker.finished_signal.connect(self.on_inference_done)
        self.worker.error_signal.connect(lambda e: QMessageBox.warning(self, "Err", e))

        self.btn_run.setEnabled(False)
        self.btn_cancel_single.setEnabled(True)

        self.prog_single.setRange(0, 100)
        self.prog_single.setValue(0)
        self.prog_single.show()

        self.sim_progress_val = 0.0
        self.sim_timer.start(100)

        self.single_start_time = time.time()  # 记录耗时开始
        self.worker.start()

    def cancel_single_inference(self):
        if hasattr(self, 'worker') and self.worker.isRunning():
            self.worker.terminate()
            self.worker.wait()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.btn_run.setEnabled(True)
            self.btn_cancel_single.setEnabled(False)

            self.sim_timer.stop()
            self.prog_single.hide()

            self.status_bar.setText("⚠️ 已取消去雾进程")
            QMessageBox.warning(self, "任务取消", "去雾进程已强制中止，显存已释放。")

    def on_inference_done(self, img_pil):
        time_cost = time.time() - self.single_start_time

        roi_rect = self.widget_side.left_view.roi_rect
        if self.chk_roi_mode.isChecked() and roi_rect:
            x, y, w, h = roi_rect
            full_img = self.current_orig_img.copy()
            full_img.paste(img_pil, (x, y))
            self.current_raw_result = full_img
        else:
            self.current_raw_result = img_pil

        self.btn_run.setEnabled(True)
        self.btn_cancel_single.setEnabled(False)

        self.sim_timer.stop()
        self.prog_single.setValue(100)
        QTimer.singleShot(1000, self.prog_single.hide)

        self.update_preview_effect()
        self.status_bar.setText("✅ 去雾完成")

        self.add_to_history(self.current_orig_img, self.current_raw_result)

        # --- [写入后台统计数据] ---
        if getattr(self, 'user_id', None):
            res_str = f"{self.current_orig_img.width}x{self.current_orig_img.height}"
            psnr, ssim = 0.0, 0.0
            if self.gt_img_pil:
                psnr, ssim = ImageUtils.calc_psnr_ssim(self.current_raw_result, self.gt_img_pil)
                if ssim == -1.0: ssim = 0.0
            db.add_analytics(self.user_id, res_str, time_cost, psnr, ssim)
            if self.username == 'admin':
                self.refresh_dashboard()

    def add_to_history(self, orig, res):
        desc = f"Result {len(self.history_data) + 1} - {time.strftime('%H:%M')}"

        if getattr(self, 'user_id', None) is not None:
            os.makedirs("history_images", exist_ok=True)
            ts = int(time.time() * 1000)
            o_path = f"history_images/orig_{ts}.png"
            r_path = f"history_images/res_{ts}.png"
            orig.save(o_path)
            res.save(r_path)
            db.add_history(self.user_id, o_path, r_path, desc)

        history_item = {'orig': orig.copy(), 'res': res.copy(), 'desc': desc}
        self.history_data.append(history_item)

        thumb = res.copy()
        thumb.thumbnail((80, 80))
        im_data = thumb.convert("RGBA").tobytes("raw", "RGBA")
        qim = QImage(im_data, thumb.size[0], thumb.size[1], QImage.Format_RGBA8888).copy()
        icon = QIcon(QPixmap.fromImage(qim))

        item = QListWidgetItem(icon, desc)
        item.setData(Qt.UserRole, len(self.history_data) - 1)
        self.list_history.addItem(item)
        self.list_history.scrollToBottom()

    def load_history_item(self, item):
        idx = item.data(Qt.UserRole)
        if idx < len(self.history_data):
            data = self.history_data[idx]
            self.current_orig_img = data['orig']
            self.current_raw_result = data['res']
            self.update_preview_effect()
            self.status_bar.setText(f"♻️ 已回溯")

    def update_preview_effect(self):
        if self.current_raw_result is None: return

        bright = self.sliders['brightness'].value()
        cont = self.sliders['contrast'].value()
        sharp = self.sliders['sharpness'].value()
        neg_strength = self.sliders['negative'].value()

        temp = self.sliders['temp'].value()
        tint = self.sliders['tint'].value()

        auto_light_status = self.chk_auto_light.isChecked()

        final_img = ImageUtils.apply_effects(
            self.current_raw_result, bright, cont, sharp, neg_strength, auto_light_status, temp, tint
        )
        self.current_final_result = final_img

        if self.view_stack.currentIndex() == 0:
            self.widget_slider.set_images(self.current_orig_img, final_img)
        else:
            self.widget_side.set_images(self.current_orig_img, final_img)

        self.update_metrics()

    def reset_effects(self):
        for k, sld in self.sliders.items():
            sld.setValue(0)
        self.update_preview_effect()

    def save_single_result(self):
        if hasattr(self, 'current_final_result') and self.current_final_result:
            path, _ = QFileDialog.getSaveFileName(self, "保存", f"res_{int(time.time())}.png", "Images (*.png)")
            if path: self.current_final_result.save(path)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls: return

        paths = [u.toLocalFile() for u in urls]

        if self.tabs.currentIndex() == 1:
            added_count = 0
            for p in paths:
                if os.path.isdir(p):
                    for fname in os.listdir(p):
                        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                            self.list_batch.addItem(os.path.join(p, fname))
                            added_count += 1
                elif os.path.isfile(p) and p.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.list_batch.addItem(p)
                    added_count += 1
            if added_count > 0:
                self.lbl_batch_status.setText(f"已通过拖拽添加 {added_count} 张图片")
        else:
            valid_imgs = [p for p in paths if os.path.isfile(p) and p.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if valid_imgs:
                self.load_single_image(valid_imgs[0])

    def delayed_init(self):
        self.status_bar.setText("正在加载 AI 模型权重...")
        QApplication.processEvents()
        try:
            config_path = 'configs/allweather.yml'
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    self.config = dict2namespace(yaml.safe_load(f))
                    self.config.device = self.device
                self.diffusion = DenoisingDiffusion(self.args, self.config)
                self.model = DiffusiveRestoration(self.diffusion, self.args, self.config)

                ckpt = "checkpoints/final_weight.pth"
                if os.path.exists(ckpt):
                    state = torch.load(ckpt, map_location=self.device)
                    if 'model' in state:
                        sd = state['model']
                    else:
                        sd = state
                    if isinstance(sd, dict): sd = {k.replace('module.', ''): v for k, v in sd.items()}
                    self.diffusion.model.load_state_dict(sd, strict=False)
                    self.status_bar.setText("✅ 模型就绪")
                else:
                    self.status_bar.setText("⚠️ 未找到权重文件")
            else:
                self.status_bar.setText("⚠️ 缺少配置文件")
        except Exception as e:
            self.status_bar.setText(f"❌ 初始化失败: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)

    login_dialog = LoginDialog()
    if login_dialog.exec_() == QDialog.Accepted:
        win = DehazeApp(login_dialog.user_id, login_dialog.username)
        win.show()
        sys.exit(app.exec_())
    else:
        sys.exit(0)