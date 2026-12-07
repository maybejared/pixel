import numpy as np
import pygame

COLS, ROWS = 224, 126
CELL_W, CELL_H = 8, 8
PORTRAIT_ASPECT = 100 / 126
SIZE = COLS * CELL_W, ROWS * CELL_H
FPS, LOOP = 30, 32
SUMMER_START = LOOP / 4
TAU = 2 * np.pi
Y, X = np.indices((ROWS, COLS))
U, V = X / COLS, Y / ROWS


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def canopy_breeze(u, v, phase):
    return np.sin(34 * u - 15 * v - 9 * phase)


def timeline(t):
    position = (t % LOOP) / (LOOP / 4)
    current = int(position)
    blend = smooth((position - current - 0.35) / 0.65)
    weights = np.zeros(4)
    weights[current] = 1 - blend
    weights[(current + 1) % 4] = blend
    return weights


def surface_mask(polygons, feather=0):
    layer = pygame.Surface((COLS, ROWS))
    for polygon in polygons:
        pygame.draw.polygon(layer, "white", [(x * COLS, y * ROWS) for x, y in polygon])
    if feather:
        layer = pygame.transform.gaussian_blur(layer, feather)
    return pygame.surfarray.array3d(layer)[..., 0].T / 255


class Scene:
    mountain = None
    conifers = False
    window_light = []
    eaves = ()

    def prepare(self, image, sharpness):
        source = pygame.surfarray.array3d(image).transpose(1, 0, 2) / 255
        softened = pygame.transform.gaussian_blur(image, 1)
        local = pygame.surfarray.array3d(softened).transpose(1, 0, 2) / 255
        edge = smooth((np.abs(source - local).max(axis=2) - 0.04) / 0.20)
        self.base = np.clip(source + sharpness * edge[..., None] * (source - local), 0, 1)
        self.value = self.base @ [0.24, 0.65, 0.11]
        rng = np.random.default_rng(26)
        self.grain = rng.random((ROWS, COLS))
        self.leaves = rng.random((440, 6))
        self.snowflakes = rng.random((420, 5))
        return self.base.transpose(2, 0, 1)

    def snow_cover(self):
        lane = (U - self.center - 0.015 * np.sin(V * 29)) / (0.018 + 0.24 * (V - 0.52).clip(0))
        patch = (0.49 + 0.24 * np.sin(U * 143 + V * 83)
                 + 0.17 * np.cos(U * 223 - V * 129) + 0.10 * self.grain)
        edge = np.sin(U * 79 - V * 61) * np.cos(U * 49 + V * 92)
        banks = smooth((np.abs(lane) + 0.15 * edge - 0.56) / 0.65)
        drifts = np.zeros_like(U)
        for offset, y, drift_width, length, slant in (
            (-0.19, 0.96, 0.15, 0.11, 0.42), (0.25, 0.98, 0.15, 0.10, -0.40),
            (-0.13, 0.87, 0.11, 0.072, 0.38), (0.19, 0.88, 0.12, 0.077, -0.37),
            (-0.08, 0.78, 0.091, 0.055, 0.29), (0.13, 0.79, 0.103, 0.059, -0.25),
            (-0.066, 0.70, 0.059, 0.035, 0.20), (0.078, 0.717, 0.083, 0.038, -0.22),
            (-0.047, 0.64, 0.042, 0.027, 0.12), (0.069, 0.66, 0.054, 0.029, -0.15),
        ):
            x = U - self.center - offset
            across = x / drift_width
            down = (V - y - slant * x - 0.017 * np.sin(x * 35)) / length
            outline = across**2 + down**2 + 0.18 * edge
            mound = (1 - smooth(outline)) * (0.62 + 0.38 * smooth((y - 0.61) / 0.37))
            drifts = np.maximum(drifts, mound)
        drifts *= banks
        up = np.vstack((drifts[:1], drifts[:-1]))
        west = np.column_stack((drifts[:, :1], drifts[:, :-1]))
        slope = smooth(0.48 + (drifts - up) * 6 + (drifts - west) * 3)
        exposed = smooth((self.value - 0.24) / 0.36)
        crust = smooth((patch + 0.34 * exposed - 0.44) / 0.27)
        tracks = np.zeros_like(U)
        for step in range(12):
            distance = (step + 2) / 13
            y = 0.565 + 0.42 * distance**2
            x = self.center + 0.015 * np.sin(y * 29) + (-1)**step * (0.005 + 0.026 * distance)
            across = (U - x - 0.18 * (V - y)) / (0.005 + 0.014 * distance)
            along = (V - y) / (0.006 + 0.018 * distance)
            track = 1 - smooth((across**2 + along**2 + 0.48 * (patch - 0.5) - 0.24) / 0.76)
            tracks = np.maximum(tracks, track)
        cover = banks * 0.98 + (1 - banks) * (0.51 + 0.32 * crust - 0.39 * tracks)
        roof_snow = self.roofs * (0.85 + 0.13 * smooth(patch))
        floor_snow = self.street * cover
        self.snow_catch = np.maximum(roof_snow, floor_snow)
        relief = self.street * (0.19 * banks + 0.81 * drifts * slope + 0.19 * drifts)
        relief += roof_snow * (0.36 * exposed + 0.14 * patch)
        relief += 0.08 * patch
        relief = np.round(relief * 8) / 8
        self.frost = [0.37, 0.48, 0.60] + relief[..., None] * [1.06, 0.94, 0.77]
        self.frost += ((self.value - 0.48) * (0.36 - 0.24 * banks))[..., None]
        texture = 0.56 * patch + 0.34 * (1 - drifts) + 0.10 * self.grain
        shelter = np.maximum(self.roofs, banks * self.street)
        self.snow_arrival = 0.12 + 0.64 * texture + 0.13 * (1 - shelter)
        sunlit = np.exp(-((U - self.sun_u - (V - 0.07) * self.sun_slope) / 0.13)**2)
        self.snow_thaw = 0.10 + 0.56 * texture + 0.23 * (1 - sunlit)
        self.depth = np.where(self.street > 0, np.clip((V - 0.53) / 0.47, 0, 1), 0.13)

    def finish(self, opening, green, blue):
        self.sky = np.maximum(opening, self.gold * 0.37 * (self.depth < 0.20))
        self.open_sky = opening
        self.foliage *= 1 - opening
        self.gold *= 1 - opening
        clusters = smooth(0.50 + 0.27 * np.sin(U * 31 + V * 20)
                          + 0.23 * np.cos(U * 49 - V * 35))
        self.leaf_threshold = 0.12 + 0.56 * clusters + 0.20 * self.grain
        self.grass = smooth((green - blue - 0.08) / 0.25) * smooth((V - 0.63) / 0.18)
        self.grass *= 1 - 0.72 * self.street
        self.distance = (1 - self.depth)**3 * np.exp(-((U - self.center) / 0.26)**2)

    def light_masks(self, x, y, foot, spread):
        ground = self.street * (1 - self.roofs)
        distance = (U - x)**2 + ((V - foot) * 0.68)**2
        row, col = np.unravel_index(np.argmin(np.where(ground > 0.65, distance, np.inf)),
                                    ground.shape)
        across = (U - U[row, col]) / spread
        along = (V - V[row, col]) / (spread * 0.62)
        pool = np.exp(-1.35 * (across**2 + along**2)) * ground
        pool *= 0.60 + 0.40 * self.value
        halo = np.exp(-((U - x) / (0.48 * spread))**2
                      - ((V - y) / (0.66 * spread))**2)
        return pool, halo

    def terrain(self, weights, seasonal_time, phase):
        spring, summer, autumn, winter = weights
        base = self.base
        value = self.value[..., None]
        green = value * [0.53, 1.20, 0.38] + [0.08, 0.11, 0.025]
        spring_color = value * [0.81, 1.12, 0.46] + [0.04, 0.11, 0.045]
        amber = value * [1.34, 0.65, 0.12] + [0.14, 0.025, 0]
        autumn_color = base + self.gold[..., None] * (amber - base)
        leaves = spring_color * spring + green * summer + autumn_color * autumn + base * winter
        foliage = self.foliage[..., None]
        color = base + foliage * (leaves - base)
        if self.conifers:
            copper = value * [1.55, 0.74, 0.26] + [0.12, 0.045, 0.015]
            autumn_canopy = autumn * smooth(self.left_leaves / 0.72)
            color += autumn_canopy[..., None] * (copper - color)
        if self.mountain is not None:
            canopy_light = smooth(0.48 + 0.27 * np.sin(U * 66 + V * 23 - 2 * phase)
                                  + 0.25 * np.cos(U * 117 - V * 47))
            warm = 1 - winter
            slope = value * [0.43, 0.55, 0.40] + [0.095, 0.17, 0.055]
            slope += autumn * np.array([0.28, 0.015, -0.016])
            color += (self.mountain_snow * warm)[..., None] * (slope - color)
            forest_tint = value * [0.50, 1.18, 0.46] + [0.045, 0.12, 0.022]
            forest_tint += canopy_light[..., None] * [0.12, 0.24, 0.02]
            forest_tint += autumn * np.array([0.39, -0.10, -0.012])
            color += (self.left_leaves * warm * 1.12).clip(0, 1)[..., None] * (forest_tint - color)
            flecks = smooth((self.grain - 0.83) / 0.17) * canopy_light
            color += (self.left_leaves * warm * flecks)[..., None] * [0.13, 0.24, 0.065]
        clusters = np.sin(U * 43 + V * 18) * np.cos(V * 37 - U * 23)
        blossom = smooth((clusters + self.grain * 0.38 - 0.48) / 0.64)
        blossom *= self.gold * spring
        color += blossom[..., None] * ([0.52, 0.17, 0.43] - color * 0.24)
        filtered = ((0.53 * color + 0.47 * value) * [0.72, 0.88, 1.03]
                    + [0.026, 0.043, 0.060])
        color += winter * (filtered - color)
        shedding = np.clip((seasonal_time - 18.9) / 4.4, 0, 1)
        regrowth = np.clip((seasonal_time - 28.5) / 3.5, 0, 1)
        leaf_loss = smooth((shedding - self.leaf_threshold) / 0.12)
        leaf_loss *= 1 - smooth((regrowth - (0.88 - self.leaf_threshold)) / 0.12)
        bare = leaf_loss * smooth((self.foliage - 0.10) / 0.62)
        branch_tone = [0.41, 0.45, 0.47] * value + [0.08, 0.105, 0.13]
        color += bare[..., None] * (branch_tone - color)
        leaf_edge = 4 * leaf_loss * (1 - leaf_loss)
        flicker = (0.5 + 0.5 * np.sin(119 * phase + 53 * self.grain))**5
        color += (leaf_edge * flicker * self.foliage * (1 - regrowth))[..., None] * [0.35, 0.18, 0.035]

        settling = np.clip((seasonal_time - 22.2) / 4.4, 0, 1)
        thawing = np.clip((seasonal_time - 27.7) / 4.3, 0, 1)
        settled = smooth((settling - self.snow_arrival) / 0.11)
        melting = smooth((thawing - self.snow_thaw) / 0.11)
        snow = self.snow_catch * settled * (1 - melting)
        color += snow[..., None] * (self.frost - color)
        cloud_cover = smooth((winter - 0.29) / 0.63)
        self.atmosphere(color, cloud_cover, phase)
        haze = np.array([0.49, 0.58, 0.57]) + cloud_cover * np.array([0.19, 0.15, 0.23])
        color += (self.distance * (0.10 + 0.39 * cloud_cover))[..., None] * (haze - color)
        luminance = color @ [0.24, 0.65, 0.11]
        saturation = 1.26 - 0.14 * winter
        color = luminance[..., None] + (color - luminance[..., None]) * saturation
        light = smooth((self.value - 0.22) / 0.52)
        breeze = 0.91 + 0.09 * np.sin(U * 32 + V * 24 + 4 * phase)
        dapple = light * (0.63 * self.foliage + 0.37 * self.street) * breeze
        color += (dapple * (1 - winter))[..., None] * [0.34, 0.23, 0.045]

        self.vegetation_motion(color, phase, spring + summer, 1 - winter, leaf_loss)
        returning_light = smooth((seasonal_time - 28.0) / 3.5)
        spring_light = max(spring, returning_light)
        light_strength = summer + (1 - summer) * 0.88 * spring_light
        light_strength += 0.24 * autumn * (1 - cloud_cover)
        color = self.sunlight(color, light_strength, leaf_loss, phase)
        color += winter * (color * [0.107, 0.245, 0.364] + [0.004, 0.015, 0.026] - color)
        glow = self.fire(color, phase, winter)
        return np.clip(color, 0, 1), glow

    def atmosphere(self, color, cloud_cover, phase):
        cloud_u = U - 0.037 * np.sin(phase)
        cloud = 0.45 + 0.30 * np.sin(cloud_u * 25 + V * 15)
        cloud += 0.24 * np.cos(cloud_u * 41 - V * 30) + 0.18 * np.sin(V * 41)
        cloud_color = np.array([0.42, 0.49, 0.58]) + smooth(cloud)[..., None] * [0.48, 0.47, 0.41]

        distance = smooth((V - 0.03) / 0.34)
        daylight = np.array([0.43, 0.60, 0.65]) + distance[..., None] * [0.18, 0.13, 0.10]
        veil = smooth(0.40 + 0.34 * np.sin((U + V * 0.22) * 28 - 0.55 * np.sin(phase))
                      + 0.26 * np.cos(V * 42 + U * 16))
        daylight += veil[..., None] * [0.068, 0.083, 0.075]
        for ridge, width, tint in (
            (0.22 + 0.032 * np.sin(U * 24 + 0.7) + 0.019 * np.cos(U * 41), 0.078, [0.32, 0.49, 0.51]),
            (0.31 + 0.031 * np.cos(U * 27) + 0.014 * np.sin(U * 57), 0.048, [0.21, 0.37, 0.37]),
        ):
            tree_line = ridge + 0.006 * np.cos(U * 280) + 0.004 * np.sin(U * 151)
            layer = smooth((V - tree_line) / width)
            daylight += (0.78 * layer)[..., None] * (tint - daylight)

        mist_center = 0.37 + 0.010 * np.sin(18 * U - phase)
        mist = np.exp(-((V - mist_center) / 0.037)**2)
        daylight += (0.51 * mist)[..., None] * ([0.68, 0.77, 0.73] - daylight)
        sky = self.open_sky * (1 - cloud_cover) + self.sky * cloud_cover
        sky_color = daylight + cloud_cover * (cloud_color - daylight)
        color += sky[..., None] * (sky_color - color)

    def vegetation_motion(self, color, phase, warm, foliage_amount, leaf_loss):
        canopy = self.foliage * (1 - leaf_loss) * foliage_amount
        grass = self.grass * warm
        breeze = canopy_breeze(U, V, phase)
        ripple = np.sin(U * 76 + V * 31 - 13 * phase)
        sway = np.rint((1.15 * breeze + 0.45 * ripple) *
                       (canopy * (1 + 0.65 * self.left_leaves) + grass)).astype(int)
        sample = color[Y, (X + sway).clip(0, COLS - 1)]
        edge_guard = np.minimum(canopy, canopy[Y, (X + sway).clip(0, COLS - 1)]) + grass * 0.6
        color += np.clip(edge_guard, 0, 0.72)[..., None] * (sample - color)
        shimmer = (0.5 + 0.5 * np.sin(self.grain * 42 + 15 * phase + 2 * breeze))**12
        sparkle = shimmer * smooth((self.grain - 0.69) / 0.28) * (0.70 * canopy + grass)
        dapple = (canopy + grass) * (0.070 * breeze + 0.035 * ripple)
        color += dapple[..., None] * [1.0, 0.89, 0.53]
        color += sparkle[..., None] * [0.40, 0.32, 0.16]

    def fire(self, color, phase, night):
        air_light = np.zeros_like(V)
        for panes, pool, halo in self.window_light:
            color += (night * panes)[..., None] * ([0.82, 0.38, 0.12] - color)
            color += (night * pool)[..., None] * [0.23, 0.106, 0.040]
            air_light += night * 0.32 * halo
        for index, ((x, y), (pool, halo)) in enumerate(zip(self.torches, self.torch_light)):
            flicker = 0.62 + 0.26 * np.sin(31 * phase + index) + 0.12 * np.sin(59 * phase)
            distance = ((U - x) / 0.022)**2 + ((V - y) / 0.025)**2
            glow = np.exp(-distance) * flicker
            spill = night * (0.56 + 0.44 * flicker)
            color += (spill * pool)[..., None] * [0.82, 0.44, 0.16]
            color += (spill * halo)[..., None] * [0.13, 0.054, 0.016]
            air_light += spill * halo
            color += glow[..., None] * [0.22, 0.095, 0.024]
            scale = 1 if index < 2 else 0.62
            for strand in (-1, 0, 1):
                lift = 0.018 + 0.010 * np.sin(47 * phase + strand * 2.4 + index)
                rise = (y + 0.006 - V) / scale
                lean = (strand * 0.0038 + 0.0028 * np.sin(37 * phase + strand + index)) * scale
                center = x + lean * (0.5 + rise * 43)
                width = scale * (0.0033 - 0.077 * rise.clip(0, 0.028))
                tongue = np.exp(-((U - center) / width)**2)
                tongue *= smooth(rise / 0.006) * (1 - smooth((rise - lift) / 0.009))
                tip = smooth(rise / max(lift, 0.010))
                flame = np.stack((np.ones_like(V), 0.94 - 0.53 * tip, 0.64 - 0.60 * tip), axis=2)
                color += tongue[..., None] * (flame - color)
            for ember in range(4):
                age = ((8 + ember) * phase / TAU + 0.23 * ember + 0.15 * index) % 1
                ex = x + 0.010 * scale * age * np.sin(phase * 9 + ember)
                ey = y - scale * (0.018 + 0.042 * age)
                spark = np.exp(-((U - ex) / 0.0031)**2 - ((V - ey) / 0.0052)**2)
                color += (spark * np.sin(np.pi * age)**2)[..., None] * [0.61, 0.24, 0.045]

        return air_light.clip(0, 1)

    def sunlight(self, color, strength, leaf_loss, phase):
        height = np.maximum(V - 0.07, 0)
        across = U - self.sun_u - height * self.sun_slope
        transmission = self.canopy_transmission(leaf_loss, phase)
        spread = 0.011 + height * (0.068 + 0.038 * leaf_loss)
        shaft = np.exp(-1.25 * (across / spread)**2)
        shaft += 0.39 * np.exp(-((across + 0.07 * height) / (spread * 0.46))**2)
        air = (self.depth < 0.20) * smooth((V - 0.04) / 0.13) * (1 - smooth((V - 0.52) / 0.14))
        air *= 0.81 + 0.19 * (1 - self.foliage * (1 - leaf_loss))
        scatter = 0.76 + 0.24 * np.sin(V * 18 + U * 21)
        beam = (strength * air * shaft * scatter * (0.54 + 0.18 * transmission))[..., None]
        color += beam * ([1.0, 0.92, 0.69] - color)
        halo = np.exp(-((U - self.sun_u) / 0.058)**2 - ((V - 0.087) / 0.089)**2)
        leaf_edges = smooth((self.value - 0.24) / 0.39) * (0.48 + 0.52 * self.foliage)
        backlight = strength * halo * (self.depth < 0.20) * leaf_edges
        color += backlight[..., None] * ([0.96, 0.98, 0.79] - color)

        road = self.street * smooth((V - 0.57) / 0.16)
        shade = 1 - transmission
        padded = np.pad(shade, ((4, 4), (7, 7)), mode="edge")
        softened = np.zeros_like(shade)
        for dy in (0, 4, 8):
            for dx in (0, 7, 14):
                softened += padded[dy:dy + ROWS, dx:dx + COLS]
        shade = smooth(softened / 9)
        color *= 1 - (strength * road * shade)[..., None] * [0.19, 0.18, 0.15]
        bounce = road * (0.58 - 0.19 * shade)
        bounce *= 0.54 + 0.46 * self.value
        color += (strength * bounce)[..., None] * [0.33, 0.23, 0.075]
        return color

    def canopy_transmission(self, leaf_loss, phase):
        opacity = self.foliage * (1 - leaf_loss)
        along = (V - 0.77) / 0.29
        across = (U - 0.565 - (V - 0.77) * self.sun_slope) / (0.18 + 0.11 * V)
        outline = across**2 + (along * 0.84)**2
        footprint = 1 - smooth((outline - 0.62) / 0.47)
        canopy_u = 0.374 + across * 0.145 + along * 0.027
        canopy_v = 0.155 + along * 0.127 + across * 0.034
        canopy_u += 0.0035 * canopy_breeze(canopy_u, canopy_v, phase)
        column = (canopy_u * COLS).clip(0, COLS - 1)
        row = (canopy_v * ROWS).clip(0, ROWS - 1)
        x, y = column.astype(int), row.astype(int)
        dx, dy = column - x, row - y
        right, below = np.minimum(x + 1, COLS - 1), np.minimum(y + 1, ROWS - 1)
        upper = opacity[y, x] * (1 - dx) + opacity[y, right] * dx
        lower = opacity[below, x] * (1 - dx) + opacity[below, right] * dx
        blocked = footprint * smooth(((upper * (1 - dy) + lower * dy) - 0.12) / 0.57)
        return 1 - blocked

    def plot(self, dots, ink, x, y, depth, sizes, tint, alpha):
        col = np.floor(x * COLS).astype(int).clip(0, COLS - 1)
        row = np.floor(y * ROWS).astype(int).clip(0, ROWS - 1)
        visible = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
        visible &= (depth + 0.045 >= self.depth[row, col]) & (alpha > 0.16)
        row, col = row[visible], col[visible]
        opacity = alpha[visible, None]
        if sizes is not None:
            dots[row, col] = np.where(ink[row, col].max(axis=1) < 95, sizes[visible], dots[row, col])
        tint = np.broadcast_to(tint, (len(x), 3))[visible]
        ink[row, col] = ink[row, col] * (1 - opacity) + tint * opacity

    def weather(self, dots, ink, weights, seasonal_time, cycle, glow):
        phase = TAU * cycle
        leaf_burst = smooth((seasonal_time - 19.2) / 1.2) * (1 - smooth((seasonal_time - 22.1) / 1.9))
        amount = 0.34 * weights[1] + 0.64 * weights[2] + 0.75 * leaf_burst
        if amount > 0:
            lane, start, depth, seed, turn, size = self.leaves.T
            depth = 0.16 + 0.85 * depth
            ground = 0.53 + 0.47 * depth
            fall = (start + cycle * (3 + (size * 4).astype(int))) % 1
            height = (ground - 0.17 + 0.14 * depth) * (1 - fall)
            rotation = phase * 9 + fall * 7 + turn * TAU
            x = self.center + (lane - 0.5) * (0.29 + 0.90 * depth)
            x += -0.12 * height + 0.0408 * depth * np.sin(rotation)
            alpha = smooth((amount - seed * 1.74) / 0.53)
            alpha *= (0.27 + 0.67 * depth) * smooth(fall / 0.13) * smooth((1 - fall) / 0.14)
            size = depth * (0.65 + 0.35 * np.abs(np.cos(rotation)))
            tint = np.array([255, 174, 48]) * (1 - weights[1]) + np.array([189, 210, 90]) * weights[1]
            self.plot(dots, ink, x, ground - height, depth,
                      (size > 0.32).astype(int) + (size > 0.62), tint, alpha)

        flurries = smooth((seasonal_time - 21.6) / 3.1) * (1 - smooth((seasonal_time - 27.1) / 4.9))
        if flurries <= 0:
            return
        spread = np.linspace(-1, 1, 7)
        for index, (edge_x, edge_y) in enumerate(self.eaves):
            age = np.clip((seasonal_time - (24.7 + 1.55 * index)) / 0.85, 0, 1)
            fade = flurries * smooth(age / 0.14) * (1 - smooth((age - 0.35) / 0.65))
            x = edge_x + (0.008 + age * 0.015) * spread - 0.009 * age
            y = edge_y + age**2 * (0.13 - 0.04 * spread**2)
            self.plot(dots, ink, x, y, 0.62, None, (161, 198, 231), fade * (0.85 - 0.3 * spread**2))

        lane, start, seed, turn, size = self.snowflakes.T
        for depth, speed, sway, opacity, offset in (
            (0.18, 3, 0.008, 0.28, 0),
            (0.55, 5, 0.016, 0.53, 1),
            (1.04, 8, 0.030, 0.77, 2),
        ):
            layer = slice(offset, None, 3)
            fall = (start[layer] + cycle * (speed + (size[layer] * 2).astype(int))) % 1
            gust = np.sin(phase * 3 + turn[layer] * TAU + fall * 5)
            x = lane[layer] + 0.09 * (fall - 0.5) + sway * gust
            ground = 0.54 + 0.57 * depth
            y = -0.08 + (ground + 0.08) * fall
            col = (x * COLS).astype(int).clip(0, COLS - 1)
            row = (y * ROWS).astype(int).clip(0, ROWS - 1)
            lit = glow[row, col]
            tint = np.array([147, 198, 232]) + lit[:, None] * [108, 32, -51]
            alpha = smooth((flurries - seed[layer] * 0.86) / 0.35)
            alpha *= (opacity + 0.20 * lit) * smooth(fall / 0.09) * smooth((1 - fall) / 0.11)
            alpha *= 0.54 + 0.46 * size[layer]
            if offset == 2:
                large = size[layer] > 0.91
                self.plot(dots, ink, x + 1 / COLS, y, depth, None, tint, alpha * large * 0.48)
            self.plot(dots, ink, x, y, depth, None, tint, alpha)

    def frame(self, t):
        seasonal_time = (t + SUMMER_START) % LOOP
        cycle = seasonal_time / LOOP
        weights = timeline(seasonal_time)
        color, glow = self.terrain(weights, seasonal_time, TAU * cycle)
        ink = np.clip(color**0.80 * 251 + 4, 0, 255).astype(np.uint8)
        dots = np.full((ROWS, COLS), 2, dtype=np.intp)
        self.weather(dots, ink, weights, seasonal_time, cycle, glow)
        return dots, ink



class PhotoScene(Scene):
    def __init__(self, directory, profile):
        self.directory = directory
        image = pygame.image.load(directory / profile["image"])
        self.conifers = profile.get("conifers", False)
        portrait_width = profile.get("portrait_width")
        source_width, source_height = image.get_size()
        framing = image.get_rect()
        if portrait_width:
            framing.width = round(source_width * portrait_width)
            framing.height = round(framing.width / PORTRAIT_ASPECT)
            framing.bottom = source_height
            image = image.subsurface(framing)
        width, height = image.get_size()
        scale = min(COLS / width, ROWS / height)
        width, height = round(width * scale), round(height * scale)
        left, top = (COLS - width) // 2, (ROWS - height) // 2
        self.crop = pygame.Rect(left * CELL_W, top * CELL_H, width * CELL_W, height * CELL_H)
        canvas = pygame.Surface((COLS, ROWS))
        canvas.blit(pygame.transform.smoothscale(image, (width, height)), (left, top))
        self.center = (left + width / 2) / COLS
        x_scale = width * source_width / framing.width
        y_scale = height * source_height / framing.height
        x_origin = left - framing.x * width / framing.width
        y_origin = top - framing.y * height / framing.height
        sun, slope = profile["sun"]
        self.sun_slope = slope * x_scale / COLS * ROWS / y_scale
        self.sun_u = (x_origin + sun * x_scale) / COLS - y_origin / ROWS * self.sun_slope

        def mask(name, feather=0):
            return surface_mask([
                [((x_origin + x * x_scale) / COLS, (y_origin + y * y_scale) / ROWS)
                 for x, y in polygon]
                for polygon in profile[name]
            ], feather=feather)

        red, green, blue = self.prepare(canvas, 1.05 if portrait_width else 0.68)
        chroma = smooth((np.minimum(red, green) - blue - 0.07) / 0.28)
        canopy = mask("foliage")
        green_leaves = smooth((green - blue - 0.035) / 0.10)
        green_leaves *= smooth((green - red + 0.025) / 0.07)
        self.left_leaves = canopy * green_leaves
        if self.conifers:
            needles = smooth((green - blue - 0.025) / 0.13)
            needles *= smooth((green - red + 0.07) / 0.08)
            self.left_leaves = canopy * np.maximum(green_leaves, needles)
        if "mountain" in profile:
            self.mountain = mask("mountain", feather=6)
            stone = smooth((self.value - 0.18) / 0.43)
            cool = smooth((blue - red + 0.035) / 0.17)
            self.mountain_snow = self.mountain * stone * cool
            ridgeline = smooth(0.54 + 0.29 * np.sin(U * 81 + V * 31)
                               + 0.17 * np.cos(U * 149 - V * 24))
            forest = self.mountain * (1 - stone) * (0.36 + 0.64 * ridgeline)
            self.left_leaves = np.maximum(self.left_leaves, forest)
        self.foliage = np.maximum(chroma * canopy, self.left_leaves)
        self.gold = self.foliage * np.maximum(
            smooth((red - green + 0.025) / 0.19), self.left_leaves
        )
        self.roofs = mask("roofs", feather=2) * (0.40 + 0.60 * smooth((self.value - 0.10) / 0.40))
        self.street = mask("ground", feather=2)
        self.snow_cover()
        self.depth = np.maximum(self.depth, 0.40 * (self.roofs > 0))
        self.finish(0.42 * mask("sky") * smooth((blue - red + 0.06) / 0.20), green, blue)
        self.torches = [((left + x * width) / COLS, (top + y * height) / ROWS)
                        for x, y in profile["torches"]]
        self.torch_light = [self.light_masks(x, y, y + 0.052, 0.082) for x, y in self.torches]


class Renderer:
    def __init__(self, scene):
        self.scene = scene
        self.output = pygame.Surface(SIZE)
        x, y = np.indices((CELL_W, CELL_H))
        distance = np.hypot(x - (CELL_W - 1) / 2, y - (CELL_H - 1) / 2)
        radii = np.array([1.25, 2.55, 3.65])
        alpha = np.clip(radii[:, None, None] + 0.65 - distance, 0, 1)
        winter_alpha = alpha.copy()
        winter_alpha[2] = 1
        transition = np.linspace(0, 1, 17)[:, None, None, None]
        self.atlases = ((alpha + transition * (winter_alpha - alpha)) * 255).astype(np.uint16)

    def draw(self, t):
        dots, ink = self.scene.frame(t)
        winter = timeline((t + SUMMER_START) % LOOP)[3]
        atlas = self.atlases[round(winter * (len(self.atlases) - 1))]
        alpha = atlas[dots.T].transpose(0, 2, 1, 3)
        colors = ink.transpose(1, 0, 2)[:, None, :, None, :]
        pixels = (alpha[..., None] * colors // 255).reshape(*SIZE, 3)
        pygame.surfarray.blit_array(self.output, pixels.astype(np.uint8))
        return self.output.subsurface(self.scene.crop)
