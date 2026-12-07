import time

import pygame


def run(make_renderer, title, fps, loop, capture):
    pygame.init()
    renderer = make_renderer()
    frame = renderer.draw(0.0)
    info = pygame.display.Info()
    width, height = frame.get_size()
    scale = min(1, 0.92 * info.current_w / width, 0.88 * info.current_h / height)
    window = pygame.display.set_mode((max(1, int(width * scale)), max(1, int(height * scale))))
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()
    t, paused = 0.0, False
    while True:
        frame = renderer.draw(t)
        window.blit(pygame.transform.smoothscale(frame, window.get_size()), (0, 0))
        pygame.display.flip()
        dt = clock.tick(fps) / 1000
        if not paused:
            t = (t + dt) % loop
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                elif event.key == pygame.K_s:
                    pygame.image.save(frame, capture.with_name(f"{capture.name}_{time.time_ns()}.png"))
