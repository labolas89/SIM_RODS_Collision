import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Wedge
from mpl_toolkits.mplot3d import Axes3D
import re

plt.rcParams['font.family'] ='Malgun Gothic'
plt.rcParams['axes.unicode_minus'] =False

# ==========================================
# 1. 데이터 파싱 및 지오메트리 로더
# ==========================================

class DoorGeometryLoader:
    def __init__(self):
        # [Line_Index][Point_Index] = (x_len, y_thick, z_height)
        # Sim Frame: X=Length(Radius), Y=Thickness(Bulge), Z=Height
        self.strips = [] 
        self.min_x = 0.0
        self.max_x = 0.0
        self.min_z = 0.0
        self.max_z = 0.0

    def parse_data(self, raw_text):
        """
        사용자 포맷의 문자열 데이터를 파싱하여 포인트 클라우드로 변환
        Format: doorSurfaceLine ID {Count, {x,y,z}, ...}
        """
        lines = raw_text.strip().split('\n')
        self.strips = []
        
        for line in lines:
            if not line.startswith("doorSurfaceLine"):
                continue
            
            # 1. 메인 중괄호 내부 추출
            main_match = re.search(r'\{(.+)\}', line)
            if not main_match: continue
            
            content = main_match.group(1)
            
            # 2. 포인트 개수(첫 숫자)와 좌표 데이터 분리
            # 예: "7, {-1.1,...}, {-1.0,...}"
            # 첫 쉼표를 기준으로 분리하면 포인트 개수와 나머지 좌표들을 나눌 수 있음
            count_part, points_part = content.split(',', 1)
            
            # 3. 포인트 단위 분리 ({x,y,z})
            # 정규식: {[^}]+} 패턴 찾기
            points_match = re.findall(r'\{([^}]+)\}', points_part)
            
            strip_points = []
            for pt_str in points_match:
                # 4. 각 좌표값 파싱 (수식 포함)
                # 예: "-1.105-0.261" -> eval() 사용하여 계산
                coords_str = pt_str.split(',')
                if len(coords_str) != 3: continue
                
                try:
                    # User Frame: 
                    # Col 0 (User X): Door Length (Negative values ~ -1.2 to 0)
                    # Col 1 (User Y): Door Thickness/Bulge
                    # Col 2 (User Z): Height
                    
                    # eval은 보안상 위험할 수 있으나, 여기서는 제한된 입력만 가정
                    u_x = eval(coords_str[0]) 
                    u_y = eval(coords_str[1])
                    u_z = eval(coords_str[2])
                    
                    # Sim Frame Mapping (X=Length, Y=Thickness):
                    # Sim X (Length) = abs(u_x) (Distance from hinge)
                    # Sim Y (Thickness) = u_y
                    # Sim Z (Height) = u_z
                    
                    sim_x = abs(u_x)
                    sim_y = u_y
                    sim_z = u_z
                    
                    strip_points.append((sim_x, sim_y, sim_z))
                except:
                    continue
            
            # Y(Length) 기준으로 정렬 (필요시)
            # 보통 Strip은 Z방향으로 정렬되어 있음. 
            # 여기서는 Strip이 수직(Vertical) 라인이라고 가정 (Z 변화)
            strip_points.sort(key=lambda p: p[2]) # 높이 순 정렬
            self.strips.append(strip_points)

        # 전체 범위 계산
        all_pts = [p for s in self.strips for p in s]
        if all_pts:
            self.min_x = min(p[0] for p in all_pts)
            self.max_x = max(p[0] for p in all_pts)
            self.min_z = min(p[2] for p in all_pts)
            self.max_z = max(p[2] for p in all_pts)
            
        # Strip을 X(Length) 순서로 정렬 (Interpolation 용)
        self.strips.sort(key=lambda s: s[0][0] if len(s)>0 else 0)

    def get_bulge_at(self, x_query, z_query):
        """
        (x, z) 위치에서의 두께(y)를 이중 선형 보간으로 계산
        """
        # 1. X축(길이) 방향에서 인접한 두 Strip 찾기
        if not self.strips: return 0.0
        
        # 범위 밖 처리
        if x_query > self.max_x: x_query = self.max_x
        if x_query < self.min_x: x_query = self.min_x
        if z_query > self.max_z: z_query = self.max_z
        if z_query < self.min_z: z_query = self.min_z

        left_strip = self.strips[0]
        right_strip = self.strips[-1]
        
        # Binary search or simple loop for strips
        for i in range(len(self.strips) - 1):
            # 해당 스트립의 대략적 X (첫점 기준)
            x1 = self.strips[i][0][0]
            x2 = self.strips[i+1][0][0]
            
            # 평균 X값으로 비교
            avg_x1 = np.mean([p[0] for p in self.strips[i]])
            avg_x2 = np.mean([p[0] for p in self.strips[i+1]])
            
            if avg_x1 <= x_query <= avg_x2:
                left_strip = self.strips[i]
                right_strip = self.strips[i+1]
                break
        
        # 2. 각 Strip 내에서 Z축(높이) 보간하여 해당 X위치의 Y값 추정
        def interpolate_z(strip, z):
            # Strip 내에서 z 앞뒤 포인트 찾기
            for j in range(len(strip)-1):
                p1 = strip[j]
                p2 = strip[j+1]
                if p1[2] <= z <= p2[2]:
                    # Linear interp of X and Y based on Z
                    ratio = (z - p1[2]) / (p2[2] - p1[2] + 1e-6)
                    x_interp = p1[0] + ratio * (p2[0] - p1[0])
                    y_interp = p1[1] + ratio * (p2[1] - p1[1])
                    return x_interp, y_interp
            # 범위 밖이면 가장 가까운 점
            if z < strip[0][2]: return strip[0][0], strip[0][1]
            return strip[-1][0], strip[-1][1]

        x_l_len, y_l_thick = interpolate_z(left_strip, z_query)
        x_r_len, y_r_thick = interpolate_z(right_strip, z_query)
        
        # 3. X축 방향 보간
        if abs(x_r_len - x_l_len) < 1e-6:
            return y_l_thick
            
        ratio_x = (x_query - x_l_len) / (x_r_len - x_l_len)
        final_y = y_l_thick + ratio_x * (y_r_thick - y_l_thick)
        
        return final_y

# ==========================================
# 2. 시스템 설정
# ==========================================

class Config:
    # 도어 치수 (데이터 로드 시 갱신됨)
    DOOR_WIDTH = 1.2        
    DOOR_HEIGHT = 1.45       
    DOOR_Z_BOTTOM = -0.16
    
    # 시뮬레이션 상수
    MAX_OPEN_ANGLE = 60     # 최대 개방 각도
    SAFETY_MARGIN = 0.20    # 충돌 후 남길 여유 거리 (m)
    SIGMA_SCALE = 2.0       # 타원체 크기 (2 sigma = 95% 신뢰구간)
    SLICE_COUNT = 3         # 수직 단면 검사 해상도 (높을수록 정밀)
    
    # 성능 최적화용 필터링 상수
    # 도어의 최대 두께(Bulge) 추정치. 
    # 실제 데이터보다 넉넉하게(보수적으로) 잡아야 충돌을 놓치지 않음.
    MAX_POSSIBLE_BULGE = 0.3 

class Tracker:
    def __init__(self, id, x, y, z, var_x, var_y, var_z):
        self.id = id
        self.x = x
        self.y = y
        self.z = z
        self.rx = np.sqrt(var_x) * Config.SIGMA_SCALE
        self.ry = np.sqrt(var_y) * Config.SIGMA_SCALE
        self.rz = np.sqrt(var_z) * Config.SIGMA_SCALE
        self.r_xy = max(self.rx, self.ry)

    def get_radius_at_z(self, z_check):
        """
        타원체의 특정 높이(z_check)에서의 수평 단면 반지름 계산
        수식: r(z) = R_max * sqrt(1 - (dz / R_z)^2)
        """
        dz = z_check - self.z
        if abs(dz) > self.rz: return 0.0
        return self.r_xy * np.sqrt(1.0 - (dz / self.rz)**2)

class CollisionInfo:
    def __init__(self, tracker_id, collision_angle, stop_angle, point, z_height):
        self.tracker_id = tracker_id
        self.collision_angle = collision_angle
        self.stop_angle = stop_angle
        self.point = point
        self.z_height = z_height

class DoorSystem:
    def __init__(self, raw_geometry_data):
        self.collisions = []    
        self.final_stop_angle = Config.MAX_OPEN_ANGLE
        self.critical_collision = None 
        
        # 도어 형상 데이터 로드
        self.geo_loader = DoorGeometryLoader()
        self.geo_loader.parse_data(raw_geometry_data)
        
        # 로드된 데이터에 맞춰 시스템 설정 자동 갱신
        if self.geo_loader.strips:
            Config.DOOR_WIDTH = self.geo_loader.max_x
            Config.DOOR_HEIGHT = self.geo_loader.max_z - self.geo_loader.min_z
            Config.DOOR_Z_BOTTOM = self.geo_loader.min_z
            print(f"[System] Geometry Loaded: Width={Config.DOOR_WIDTH:.2f}m, Height Range=[{Config.DOOR_Z_BOTTOM:.2f}, {self.geo_loader.max_z:.2f}]")

    def calculate_collisions(self, trackers):
        """
        [핵심 알고리즘] 모든 트래커에 대해 도어 충돌 가능성을 계산
        복잡도: O(N * SliceCount) - 매우 빠름
        """
        self.collisions = []
        self.final_stop_angle = Config.MAX_OPEN_ANGLE
        self.critical_collision = None
        
        for t in trackers:
            # -------------------------------------------------------
            # 1. Z축(높이) 1차 필터링 (Pruning)
            # -------------------------------------------------------
            # 장애물의 전체 높이 범위가 도어의 높이 범위와 전혀 겹치지 않으면
            # 충돌할 수 없으므로 계산 건너뜀 (예: 바닥의 납작한 돌, 머리 위 표지판)
            if t.z + t.rz < self.geo_loader.min_z or t.z - t.rz > self.geo_loader.max_z:
                continue

            # -------------------------------------------------------
            # 2. XY 평면 거리 1차 필터링 (Pruning)
            # -------------------------------------------------------
            dist_center = np.sqrt(t.x**2 + t.y**2)
            
            # 필터링 조건: 장애물 거리 > (도어 회전 반경 + 도어 최대 두께 + 장애물 반경)
            # Config.MAX_POSSIBLE_BULGE(0.3m)는 도어가 튀어나온 정도를 보수적으로 잡은 값입니다.
            # 이 거리보다 멀면 도어를 아무리 열어도 물리적으로 닿을 수 없습니다.
            limit_dist = Config.DOOR_WIDTH + Config.MAX_POSSIBLE_BULGE + t.r_xy
            
            if dist_center > limit_dist:
                continue # 너무 멀리 있음

            # -------------------------------------------------------
            # 3. 수직 단면(Slice) 샘플링 검사
            # -------------------------------------------------------
            # 장애물은 3차원 타원체이므로 높이마다 뚱뚱한 정도(반경)가 다릅니다.
            # 도어 또한 높이마다 튀어나온 정도(Bulge)가 다릅니다.
            # 따라서 장애물의 Z축 범위 내에서 여러 높이(Slice)를 잘라서 검사합니다.
            
            # 검사할 높이 범위 설정 (도어와 장애물이 겹치는 구간)
            z_start = max(t.z - t.rz, self.geo_loader.min_z)
            z_end = min(t.z + t.rz, self.geo_loader.max_z)
            
            # 균등한 간격으로 검사 높이 생성
            check_zs = np.linspace(z_start, z_end, Config.SLICE_COUNT)
            
            min_angle_for_tracker = Config.MAX_OPEN_ANGLE
            best_slice = None

            for z_h in check_zs:
                # A. 해당 높이에서의 장애물 유효 반경 계산
                r_obs_slice = t.get_radius_at_z(z_h)
                if r_obs_slice <= 0: continue # 반경이 없으면 건너뜀

                # B. 해당 높이에서의 도어 두께(Bulge) 조회
                # 장애물 중심 거리만큼 떨어진 도어 표면 지점의 두께를 가져옵니다.
                # (도어 너비보다 먼 경우, 도어 끝단(Width)의 두께를 사용)
                target_door_r = min(dist_center, Config.DOOR_WIDTH)
                bulge_val = self.geo_loader.get_bulge_at(target_door_r, z_h)
                
                # C. 유효 두께(Effective Thickness) 계산
                # 충돌 임계 거리 = 장애물 반경 + 도어 튀어나옴
                eff_thickness = r_obs_slice + bulge_val
                
                # D. 충돌 각도 계산 (기하학적 역산)
                if dist_center <= eff_thickness:
                    # 이미 겹쳐있거나 너무 가까움 -> 즉시 정지 필요 (0도)
                    calc_angle = 0.0
                else:
                    # 1) 장애물의 방위각 (Azimuth) 계산 (atan2)
                    phi_obs = np.degrees(np.arctan2(t.x, t.y))
                    
                    # 2) 두께에 의한 각도 보정값 (Delta Angle) 계산
                    # 삼각형의 법칙: sin(delta) = (유효두께) / (중심거리)
                    # arcsin을 사용하여 정확한 각도를 구함
                    sin_val = eff_thickness / dist_center
                    # 수치 오류 방지 (clamp)
                    if sin_val > 1.0: sin_val = 1.0 
                    
                    delta_rad = np.arcsin(sin_val)
                    
                    # 3) 최종 충돌 각도 = 장애물 방위각 - 두께 보정각
                    calc_angle = phi_obs - np.degrees(delta_rad)

                # E. 최솟값 갱신 (가장 빨리 닿는 각도 찾기)
                if calc_angle < min_angle_for_tracker:
                    min_angle_for_tracker = calc_angle
                    
                    # 충돌 지점 좌표 계산 (시각화용)
                    rad = np.radians(calc_angle)
                    # 도어 좌표계(Local: x=length, y=bulge)에서 회전 변환(Global)
                    # Global X = LocalX*sin + LocalY*cos (Lateral)
                    # Global Y = LocalX*cos - LocalY*sin (Forward)
                    c_x = target_door_r * np.sin(rad) + bulge_val * np.cos(rad)
                    c_y = target_door_r * np.cos(rad) - bulge_val * np.sin(rad)
                    
                    best_slice = (calc_angle, (c_x, c_y, z_h), z_h)

            # -------------------------------------------------------
            # 4. 결과 저장
            # -------------------------------------------------------
            if best_slice and min_angle_for_tracker < Config.MAX_OPEN_ANGLE:
                col_ang, pt, z_h = best_slice
                
                # 안전 마진 적용
                # 마진 각도 = SafetyMargin / 충돌지점거리
                # 거리가 가까울수록 마진 각도는 커져야 함
                eff_radius = min(dist_center, Config.DOOR_WIDTH)
                if eff_radius > 0:
                    margin_deg = np.degrees(Config.SAFETY_MARGIN / eff_radius)
                else:
                    margin_deg = 0
                
                stop_ang = max(0, col_ang - margin_deg)
                
                self.collisions.append(CollisionInfo(t.id, col_ang, stop_ang, pt, z_h))

        # -------------------------------------------------------
        # 5. 최종 정지 각도 결정 (Min Logic)
        # -------------------------------------------------------
        if self.collisions:
            # 가장 보수적인(작은) 정지 각도를 선택
            self.collisions.sort(key=lambda c: c.stop_angle)
            self.critical_collision = self.collisions[0]
            self.final_stop_angle = self.critical_collision.stop_angle

# ==========================================
# 3. 시각화 및 테스트
# ==========================================

def visualize_scenario(trackers, door_sys, title):
    fig = plt.figure(figsize=(14, 7))
    fig.suptitle(title)
    
    # Top View
    ax1 = fig.add_subplot(121)
    ax1.set_title(f"Top View (Stop: {door_sys.final_stop_angle:.1f}°)")
    ax1.grid(True, linestyle=':')
    
    # 궤적
    wedge = Wedge((0,0), Config.DOOR_WIDTH, 90-Config.MAX_OPEN_ANGLE, 90, color='b', alpha=0.05)
    ax1.add_patch(wedge)
    
    # 장애물
    for t in trackers:
        is_crit = door_sys.critical_collision and door_sys.critical_collision.tracker_id == t.id
        col = 'red' if is_crit else 'gray'
        e = Ellipse((t.x, t.y), t.r_xy*2, t.r_xy*2, color=col, alpha=0.3)
        ax1.add_patch(e)
        ax1.text(t.x, t.y, f"ID{t.id}")
        
    # 도어 형상 (정지 각도에서의 단면)
    stop_rad = np.radians(door_sys.final_stop_angle)
    
    # 시각화를 위해 도어 길이 방향으로 점들을 찍어서 연결
    x_samples = np.linspace(0, Config.DOOR_WIDTH, 30)
    door_curve_x, door_curve_y = [], []
    
    # 시각화 높이는 '가장 튀어나온 높이' 근처로 잡음 (대략 0.7m?)
    vis_z = 0.7
    
    for x_len in x_samples:
        bulge = door_sys.geo_loader.get_bulge_at(x_len, vis_z)
        # 회전 변환 (Local: x=length, y=bulge -> Global)
        gx = x_len * np.sin(stop_rad) + bulge * np.cos(stop_rad)
        gy = x_len * np.cos(stop_rad) - bulge * np.sin(stop_rad)
        door_curve_x.append(gx)
        door_curve_y.append(gy)
    
    ax1.plot(door_curve_x, door_curve_y, 'g-', lw=2, label='Door Profile')
    ax1.plot(0,0,'ko')
    
    # 모든 충돌 지점 표시
    for c in door_sys.collisions:
        pt = c.point
        is_crit = (c == door_sys.critical_collision)
        color = 'red' if is_crit else 'orange'
        marker = 'X' if is_crit else 'x'
        ax1.plot(pt[0], pt[1], marker=marker, color=color, ms=10, label='Impact' if is_crit else None)

    ax1.axis('equal')
    ax1.set_xlim(-0.5, 2.0); ax1.set_ylim(-0.5, 2.0)

    # 3D View
    ax2 = fig.add_subplot(122, projection='3d')
    
    # 도어 메쉬 생성 (실제 데이터 기반)
    x_m = np.linspace(0, Config.DOOR_WIDTH, 15)
    z_m = np.linspace(Config.DOOR_Z_BOTTOM, door_sys.geo_loader.max_z, 15)
    X_len_mesh, Z_mesh = np.meshgrid(x_m, z_m)
    Y_bulge_mesh = np.zeros_like(X_len_mesh)
    
    for i in range(X_len_mesh.shape[0]):
        for j in range(X_len_mesh.shape[1]):
            Y_bulge_mesh[i,j] = door_sys.geo_loader.get_bulge_at(X_len_mesh[i,j], Z_mesh[i,j])
            
    # 회전 변환 (Local -> Global)
    X_glob = X_len_mesh * np.sin(stop_rad) + Y_bulge_mesh * np.cos(stop_rad)
    Y_glob = X_len_mesh * np.cos(stop_rad) - Y_bulge_mesh * np.sin(stop_rad)
    
    ax2.plot_surface(X_glob, Y_glob, Z_mesh, color='green', alpha=0.2)
    
    # 장애물
    for t in trackers:
        # wireframe sphere
        u = np.linspace(0, 2*np.pi, 10)
        v = np.linspace(0, np.pi, 10)
        x = t.rx * np.outer(np.cos(u), np.sin(v)) + t.x
        y = t.ry * np.outer(np.sin(u), np.sin(v)) + t.y
        z = t.rz * np.outer(np.ones(np.size(u)), np.cos(v)) + t.z
        ax2.plot_wireframe(x, y, z, color='gray', alpha=0.3)
        
    # 모든 충돌 지점 3D에 표시
    for c in door_sys.collisions:
        pt = c.point
        is_crit = (c == door_sys.critical_collision)
        color = 'red' if is_crit else 'orange'
        marker = 'X' if is_crit else 'x'
        ax2.scatter(pt[0], pt[1], pt[2], color=color, s=100, marker=marker, label='Critical Impact' if is_crit else 'Potential Impact')
        
    ax2.set_xlim(-0.5, 1.5); ax2.set_ylim(-0.5, 1.5); ax2.set_zlim(-0.5, 2.0)
    plt.show()

# ==========================================
# 4. 실행
# ==========================================

def main():
    # 제공된 커스텀 도어 데이터
    raw_door_data = """
doorSurfaceLine 0 {7, {-1.105641-0.261+0.131, -0.064928+0.141, -0.159922+0.012-0.06}, {-1.085271-0.261+0.131, +0.033687, -0.009233}, {-1.103565-0.261+0.131, +0.008302, +0.142529}, {-1.087694-0.131, +0.041503, +0.491616}, {-1.110435-0.031, -0.003088, +0.733161}, {-1.154562-0.031, -0.140200, +1.067395}, {-1.178761-0.031, -0.228748, +1.293438}}
doorSurfaceLine 1 {7, {-0.550000, -0.062139+0.141, -0.160115+0.012-0.06}, {-0.550000, +0.033812, -0.009233}, {-0.550000, +0.012687, +0.142529}, {-0.550000, +0.040257, +0.491616}, {-0.550000, -0.007802, +0.733161}, {-0.550000, -0.155832, +1.067395}, {-0.550000, -0.176348, +1.171512}}
doorSurfaceLine 2 {7, {-0.350000, -0.060620+0.141, -0.160171+0.012-0.06}, {-0.350000, +0.034313, -0.009233}, {-0.350000, +0.013048, +0.142529}, {-0.350000, +0.037421, +0.491616}, {-0.350000, -0.012253, +0.733161}, {-0.369675, -0.140838, +1.067395}, {-0.369675, -0.140838, +1.068395}}
doorSurfaceLine 3 {7, {+0.017275, -0.052742+0.141, -0.160217+0.012-0.06}, {+0.038571, +0.037203, -0.009233}, {+0.033401, +0.036110, +0.142529}, {+0.049962, +0.031936, +0.491616}, {+0.031377, -0.024929, +0.733161}, {+0.031377, -0.024929, +0.812323}, {+0.031377, -0.024929, +0.813323}}
    """
    
    door_sys = DoorSystem(raw_door_data)

    # sim3.py의 테스트 케이스들을 통합
    scenarios = [
        {
            "name": "CASE 01: 웨이스트 라인(중간) 충돌",
            "desc": "가장 튀어나온 부분(H=0.7m) 충돌. 일반적인 기둥 시나리오.",
            "trackers": [Tracker(1, x=0.7, y=0.5, z=0.7, var_x=0.01, var_y=0.01, var_z=0.05)]
        },
        {
            "name": "CASE 02: 도어 상단(Tumblehome) 회피",
            "desc": "CASE 1과 동일 위치지만 높이가 1.2m. 도어 상단이 안으로 기울어져 충돌 회피 기대.",
            "trackers": [Tracker(2, x=0.7, y=0.5, z=1.25, var_x=0.01, var_y=0.01, var_z=0.02)]
        },
        {
            "name": "CASE 03: 도어 상단(Tumblehome) 충돌",
            "desc": "도어가 안으로 기울어져 있지만 장애물이 더 가까워 결국 상단에서 충돌.",
            "trackers": [Tracker(3, x=0.5, y=0.4, z=1.25, var_x=0.01, var_y=0.01, var_z=0.02)]
        },
        {
            "name": "CASE 04: 도어 하단(Bottom) 연석 충돌",
            "desc": "도어 최하단(0.3m) 근처의 낮은 장애물(연석).",
            "trackers": [Tracker(4, x=0.6, y=0.4, z=0.32, var_x=0.01, var_y=0.01, var_z=0.01)]
        },
        {
            "name": "CASE 05: 도어 하단 여유 (Safe)",
            "desc": "장애물이 아주 낮아(0.15m) 도어(0.3m) 밑으로 통과.",
            "trackers": [Tracker(5, x=0.6, y=0.4, z=0.15, var_x=0.005, var_y=0.005, var_z=0.005)]
        },
        {
            "name": "CASE 06: 도어 끝단(Edge) 충돌",
            "desc": "도어가 완전히 열릴 때 끝부분(Y=1.1m) 궤적에 걸리는 장애물.",
            "trackers": [Tracker(6, x=0.9, y=0.9, z=0.7, var_x=0.02, var_y=0.02, var_z=0.05)]
        },
        {
            "name": "CASE 07: 좁은 틈새 (Partial Opening)",
            "desc": "힌지 근처 장애물로 인해 도어가 조금만(약 15도) 열리고 멈춰야 함.",
            "trackers": [Tracker(7, x=0.3, y=0.1, z=0.6, var_x=0.005, var_y=0.005, var_z=0.02)]
        },
        {
            "name": "CASE 08: 원거리 안전 장애물",
            "desc": "차량 주변에 있지만 도어 개방 반경(1.1m) 밖에 있어 안전함.",
            "trackers": [Tracker(8, x=1.5, y=1.5, z=0.5, var_x=0.05, var_y=0.05, var_z=0.05)]
        },
        {
            "name": "CASE 09: 최대 개방각 밖 장애물",
            "desc": "반경 내에 있지만 각도가 70도로, 최대 개방각(60도)보다 뒤에 있어 충돌 안함.",
            "trackers": [Tracker(9, x=1.0, y=-0.2, z=0.7, var_x=0.02, var_y=0.02, var_z=0.02)] # Y가 음수거나 X가 커서 각도가 큼
        },
        {
            "name": "CASE 10: 복합 상황 (Multi-Object)",
            "desc": "낮은 돌(안전) + 상단 기둥(충돌). 가장 위험한 충돌을 감지해야 함.",
            "trackers": [
                Tracker(101, x=0.6, y=0.4, z=0.1, var_x=0.01, var_y=0.01, var_z=0.01), # 돌 (Safe)
                Tracker(102, x=0.8, y=0.5, z=1.2, var_x=0.01, var_y=0.01, var_z=0.02)  # 기둥 (Tumblehome 고려 회피 될수도/충돌할수도)
            ]
        },
        {
            "name": "CASE 12: 다중 장애물 (가까운 것 vs 먼 것)",
            "desc": "가까운 장애물(ID:201)과 먼 장애물(ID:202) 모두 충돌 가능성 있음. 더 작은 각도 선택 확인.",
            "trackers": [
                Tracker(201, x=0.4, y=0.2, z=0.7, var_x=0.005, var_y=0.005, var_z=0.05),
                Tracker(202, x=0.9, y=0.8, z=0.7, var_x=0.01, var_y=0.01, var_z=0.05)
            ]
        },
        {
            "name": "CASE 13: 예외 상황 (장애물 끼임)",
            "desc": "장애물이 이미 도어에 반쯤 걸쳐 있어, 열기 전부터 충돌 상태. 정지각 0도 예상.",
            # 도어 bulge(약 0.05m) + 장애물 반경(0.1m) > 장애물 x좌표(0.1m) -> 이미 충돌
            "trackers": [Tracker(301, x=0.1, y=0.6, z=0.7, var_x=0.01, var_y=0.01, var_z=0.05)]
        },
        {
            "name": "CASE 14: 예외 상황 (장애물 내부 진입)",
            "desc": "장애물이 도어 개방 반경 안쪽(힌지 근처)에 위치. 정지각 0도 예상.",
            # 힌지(0,0)에 매우 가까움
            "trackers": [Tracker(401, x=0.05, y=0.05, z=0.7, var_x=0.002, var_y=0.002, var_z=0.05)]
        },
        {
            "name": "CASE 15: 다중 충돌 (하단 vs 중간)",
            "desc": "낮은 장애물과 중간 높이 장애물이 모두 충돌 경로에 있음. 더 작은 정지 각도를 유발하는 장애물을 식별해야 함.",
            "trackers": [
                Tracker(501, x=0.5, y=0.3, z=0.4, var_x=0.01, var_y=0.01, var_z=0.05), # 더 가깝고 낮음
                Tracker(502, x=0.8, y=0.6, z=0.7, var_x=0.01, var_y=0.01, var_z=0.05)  # 더 멀고 중간 높이
            ]
        },
        {
            "name": "CASE 16: 다중 충돌 (안전한 장애물과 위험한 장애물)",
            "desc": "힌지 근처의 높은 장애물(안전 예상)과 일반적인 기둥 장애물(충돌 예상)이 공존. 위험한 장애물만 감지해야 함.",
            "trackers": [
                Tracker(601, x=0.7, y=0.5, z=0.7, var_x=0.01, var_y=0.01, var_z=0.05), # 일반적인 충돌 장애물
                Tracker(602, x=0.2, y=0.2, z=1.2, var_x=0.005, var_y=0.005, var_z=0.02)  # 힌지 근처지만 높아서 안전할 수 있음
            ]
        }

    ]

    print("========== Door Collision Simulation with Imported Test Cases ==========\n")

    for s in scenarios:
        print(f"--- {s['name']} ---")
        print(f"Desc: {s['desc']}")
        
        door_sys.calculate_collisions(s['trackers'])
        
        if door_sys.critical_collision:
            c = door_sys.critical_collision
            print(f" >> [충돌 발생] ID:{c.tracker_id}")
            print(f" >> 충돌 높이(Z): {c.z_height:.2f}m")
            print(f" >> 정지 각도: {c.stop_angle:.1f}° (충돌각: {c.collision_angle:.1f}°)")
        else:
            print(" >> [안전] 충돌 없음.")

        print("Visualizing... (Close window to proceed to the next scenario)")
        visualize_scenario(s['trackers'], door_sys, s['name'])
        print("-" * 50 + "\n")

if __name__ == "__main__":
    main()