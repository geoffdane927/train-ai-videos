import math
from pathlib import Path

import numpy as np
import pygame
import torch
import torch.nn.functional as F

from renderer import render_scene, is_wall
from model import HybridEnhancer
from settings import LOW_WIDTH, LOW_HEIGHT, WINDOW_SCALE, FOV, MOVE_SPEED, RUN_MULTIPLIER, MODEL_PATH

def load_enhancer():
    path = Path(MODEL_PATH)
    if not path.exists():
        print("No trained checkpoint found. Using normal upscaling; run train.bat first.")
        return None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridEnhancer().to(device)
    try:
        saved = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        model.eval()
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        print("AI enhancement loaded on", device)
        return model, device
    except Exception as exc:
        print("Could not load AI model:", exc)
        return None, None

def main():
    pygame.init()
    pygame.display.set_caption("Lumen Vale — Hybrid AI Rendering")
    screen = pygame.display.set_mode((LOW_WIDTH*WINDOW_SCALE, LOW_HEIGHT*WINDOW_SCALE))
    clock = pygame.time.Clock()
    model, device = load_enhancer()
    player_x, player_y, angle = 1.8, 1.8, 0.0
    enhanced = model is not None
    mouse_locked = True
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    font = pygame.font.SysFont("consolas", 15)
    frame_count = 0
    running = True

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    enhanced = not enhanced if model is not None else False
                elif event.key == pygame.K_TAB:
                    mouse_locked = not mouse_locked
                    pygame.event.set_grab(mouse_locked)
                    pygame.mouse.set_visible(not mouse_locked)
            elif event.type == pygame.MOUSEMOTION and mouse_locked:
                angle += event.rel[0] * 0.0028

        keys = pygame.key.get_pressed()
        speed = MOVE_SPEED * (RUN_MULTIPLIER if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else 1.0) * dt
        forward = (1 if keys[pygame.K_w] else 0) - (1 if keys[pygame.K_s] else 0)
        strafe = (1 if keys[pygame.K_d] else 0) - (1 if keys[pygame.K_a] else 0)
        dx = (math.cos(angle)*forward - math.sin(angle)*strafe) * speed
        dy = (math.sin(angle)*forward + math.cos(angle)*strafe) * speed
        if not is_wall(player_x + dx*1.8, player_y):
            player_x += dx
        if not is_wall(player_x, player_y + dy*1.8):
            player_y += dy

        low = render_scene(player_x, player_y, angle, LOW_WIDTH, LOW_HEIGHT, quality=0)
        if enhanced and model is not None:
            tensor = torch.from_numpy(low.copy()).to(device).permute(2,0,1).float().div_(255).unsqueeze(0)
            if device.type == "cuda":
                tensor = tensor.contiguous(memory_format=torch.channels_last)
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    output = model(tensor)
            frame = (output[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
            surface = pygame.surfarray.make_surface(np.transpose(frame, (1,0,2)))
        else:
            surface = pygame.surfarray.make_surface(np.transpose(low, (1,0,2)))
        screen.blit(pygame.transform.scale(surface, screen.get_size()), (0,0))

        frame_count += 1
        if frame_count % 10 == 0:
            label = f"LUMEN VALE  |  AI: {'ON' if enhanced else 'OFF'}  |  {clock.get_fps():.0f} FPS"
        overlay = font.render(label if 'label' in locals() else "LUMEN VALE", True, (230,238,220))
        screen.blit(overlay, (12, 10))
        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()
