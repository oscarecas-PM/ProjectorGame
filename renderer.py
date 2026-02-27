import pygame
import numpy as np
import config


def draw_scene(surface, scene, scale=1.0, offset=(0, 0), show_regions=False):
    """Draw the full scene onto the given surface."""
    ox, oy = offset

    # Background wall
    lamp = scene.elements.get("lamp")
    lamp_on = lamp and lamp.state == "on"
    wall_color = config.COLOR_WALL_LIT if lamp_on else config.COLOR_WALL_DARK
    scene_rect = pygame.Rect(ox, oy,
                             int(config.PROJECTOR_WIDTH * scale),
                             int(config.PROJECTOR_HEIGHT * scale))
    pygame.draw.rect(surface, wall_color, scene_rect)

    # Draw ambient glow when lamp is on
    if lamp_on:
        glow_surf = pygame.Surface((scene_rect.w, scene_rect.h), pygame.SRCALPHA)
        lx = int(lamp.position[0] * scale)
        ly = int(lamp.position[1] * scale)
        for radius in range(400, 50, -20):
            r = int(radius * scale)
            alpha = max(5, 30 - (radius // 15))
            pygame.draw.circle(glow_surf, (255, 230, 180, alpha), (lx, ly), r)
        surface.blit(glow_surf, (ox, oy))

    for element in scene.elements.values():
        if element.type == "switch":
            _draw_switch(surface, element, scale, offset)
        elif element.type == "lamp":
            _draw_lamp(surface, element, scale, offset)

        # Draw interactive regions in dev mode
        if show_regions and element.interactive_region:
            rx, ry, rw, rh = element.interactive_region
            region_rect = pygame.Rect(
                ox + int(rx * scale), oy + int(ry * scale),
                int(rw * scale), int(rh * scale)
            )
            pygame.draw.rect(surface, config.COLOR_GREEN, region_rect, 2)


def _draw_switch(surface, element, scale, offset):
    ox, oy = offset
    x, y = element.position
    w, h = element.size
    sx = ox + int(x * scale)
    sy = oy + int(y * scale)
    sw = int(w * scale)
    sh = int(h * scale)

    # Switch plate
    plate_rect = pygame.Rect(sx, sy, sw, sh)
    pygame.draw.rect(surface, config.COLOR_SWITCH_PLATE, plate_rect)
    pygame.draw.rect(surface, config.COLOR_DARK_GRAY, plate_rect, max(1, int(2 * scale)))

    # Toggle lever
    lever_w = int(30 * scale)
    lever_h = int(40 * scale)
    lever_x = sx + (sw - lever_w) // 2

    state_data = element.get_state_data()
    if state_data.get("toggle_position") == "up":
        lever_y = sy + int(15 * scale)
    else:
        lever_y = sy + sh - lever_h - int(15 * scale)

    lever_rect = pygame.Rect(lever_x, lever_y, lever_w, lever_h)
    pygame.draw.rect(surface, config.COLOR_SWITCH_TOGGLE, lever_rect)
    pygame.draw.rect(surface, config.COLOR_DARK_GRAY, lever_rect, max(1, int(1 * scale)))

    # Label
    font_size = max(12, int(16 * scale))
    font = pygame.font.SysFont(None, font_size)
    label = font.render("SWITCH", True, config.COLOR_DARK_GRAY)
    label_rect = label.get_rect(centerx=sx + sw // 2, top=sy + sh + int(5 * scale))
    surface.blit(label, label_rect)


def _draw_lamp(surface, element, scale, offset):
    ox, oy = offset
    x, y = element.position
    w, h = element.size
    cx = ox + int(x * scale)
    cy = oy + int(y * scale)

    state_data = element.get_state_data()
    lit = state_data.get("lit", False)

    # Lamp cord
    cord_top = cy - int(50 * scale)
    pygame.draw.line(surface, config.COLOR_DARK_GRAY,
                     (cx, cord_top), (cx, cy), max(1, int(3 * scale)))

    # Lampshade (trapezoid)
    shade_top_w = int(60 * scale)
    shade_bot_w = int(140 * scale)
    shade_h = int(80 * scale)
    shade_color = config.COLOR_LAMP_ON if lit else config.COLOR_LAMP_OFF
    points = [
        (cx - shade_top_w // 2, cy),
        (cx + shade_top_w // 2, cy),
        (cx + shade_bot_w // 2, cy + shade_h),
        (cx - shade_bot_w // 2, cy + shade_h),
    ]
    pygame.draw.polygon(surface, shade_color, points)
    pygame.draw.polygon(surface, config.COLOR_DARK_GRAY, points, max(1, int(2 * scale)))

    # Light bulb area / glow
    if lit:
        bulb_y = cy + shade_h
        glow_surf = pygame.Surface((int(200 * scale), int(200 * scale)), pygame.SRCALPHA)
        center = (int(100 * scale), int(40 * scale))
        for r in range(int(80 * scale), int(10 * scale), -5):
            alpha = max(5, 40 - r // int(max(1, 3 * scale)))
            pygame.draw.circle(glow_surf, (255, 240, 200, alpha), center, r)
        surface.blit(glow_surf,
                     (cx - int(100 * scale), bulb_y - int(40 * scale)))

    # Bulb
    bulb_r = int(15 * scale)
    bulb_y = cy + int(80 * scale)
    bulb_color = config.COLOR_WARM_YELLOW if lit else config.COLOR_LIGHT_GRAY
    pygame.draw.circle(surface, bulb_color, (cx, bulb_y), bulb_r)
    pygame.draw.circle(surface, config.COLOR_DARK_GRAY, (cx, bulb_y), bulb_r, max(1, int(1 * scale)))


def draw_camera_feed(surface, frame, offset, size):
    """Draw an OpenCV frame (BGR numpy array) onto the pygame surface."""
    if frame is None:
        # Draw placeholder
        rect = pygame.Rect(offset[0], offset[1], size[0], size[1])
        pygame.draw.rect(surface, config.COLOR_DARK_GRAY, rect)
        font = pygame.font.SysFont(None, 30)
        text = font.render("No Camera Feed", True, config.COLOR_LIGHT_GRAY)
        text_rect = text.get_rect(center=rect.center)
        surface.blit(text, text_rect)
        return

    import cv2
    # Convert BGR to RGB, resize, and blit
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, size)
    # OpenCV gives (h, w, c) — pygame wants (w, h) surface
    pg_surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    surface.blit(pg_surface, offset)
