import argparse
import curses
import math
import random
from dataclasses import dataclass

import numpy as np
from numpy import float64
from numpy import typing as npt

DT = 0.02

G = np.array([0.0, 1.0], dtype=np.float64)
MASS = 5.0
GAS_CONST = 30.0
REST_DENS = 0.55
VISC = 0.5
COHESION = 1.0
DRAG = 0.05

H = 6.0
HSQ = H**2
POLY6 = 4.0 / (math.pi * H**8)  # smoothing kernel
SPIKY_GRAD = -30.0 / (math.pi * H**5)  # gradient of smoothing kernel
VISC_LAP = 40.0 / (math.pi * H**5)  # laplacian of smoothing kernel

HEAT_EXCHANGE = 0.1
HEATING_RATE = 0.4
COOLING_RATE = 0.2


@dataclass(eq=False)
class Particle:
    pos: npt.NDArray
    v: npt.NDArray
    f: npt.NDArray
    p: float  # pressure
    rho: float  # density
    t: float  # temperature
    rng: float  # random value used to determine heat retention behavior
    ht: float = 0.0  # the amount of heat transfer experienced by the particle in the current frame


def get_braille(frame: npt.NDArray, start: tuple[int, int]) -> str:
    """gets the braille

    Best Wishes:
        6 7 on a merry rizzmas,- wolf - instrikist
    """
    braille_zero = ord("⠀")  # this is not an empty string...trust me bro
    thing = 0

    key = 0
    if frame[start[0]][start[1]]:
        thing |= 2**0
        key += 1

    if frame[start[0]][start[1] + 1]:
        thing |= 2**1
        key += 1

    if frame[start[0]][start[1] + 2]:
        thing |= 2**2
        key += 1

    if frame[start[0]][start[1] + 3]:
        thing |= 2**6
        key += 1

    if frame[start[0] + 1][start[1]]:
        thing |= 2**3
        key += 1

    if frame[start[0] + 1][start[1] + 1]:
        thing |= 2**4
        key += 1

    if frame[start[0] + 1][start[1] + 2]:
        thing |= 2**5
        key += 1

    if frame[start[0] + 1][start[1] + 3]:
        thing |= 2**7
        key += 1

    return chr(braille_zero + thing)


def init(width: float, height: float) -> tuple[Particle, ...]:
    """initializes our particles

    Advice from the Bored:
        Magic number replace later - bwopbwop1
    """

    rng = random.Random()
    particles: list[Particle] = []
    for _ in range(150):
        position = np.array(
            [rng.randint(0, int(width - 1)), rng.randint(0, int(height - 1))], dtype=float64
        )
        velocity = [rng.gauss(0, 2), rng.gauss(0, 2)]
        vel = np.array(velocity, dtype=float64)
        particles.append(
            Particle(
                position,
                vel,
                np.array([0, 0], dtype=float64),
                0,
                0,
                random.uniform(0, 1),
                random.uniform(0, 10),
            )
        )

    return tuple(p for p in particles)


def clamp(val: float, min_val: float, max_val: float) -> float:
    return min(max_val, max(val, min_val))


def cursed_main(window: curses.window):
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", "-w", type=int, default=60)
    parser.add_argument("--height", type=int, default=120)

    args = parser.parse_args()

    width, height = args.width, args.height
    particles = init(width, height)

    for i in range(16):
        curses.init_color(
            i + 50,
            int(clamp(900 - i * 30, 0, 1000)),
            int(clamp(600 - i * 30, 0, 1000)),
            int(clamp(1000 - i * 30, 0, 1000)),
        )
        curses.init_pair(i + 50, i + 50, 0)

    sim_time: float = 0.0
    while True:
        step(particles, width, height, sim_time)
        render(window, particles, width, height)
        sim_time += DT


def compute_density_presure(
    particles: tuple[Particle, ...], height: int, width: int, sim_time: float
):
    """

    Reference:
        https://lucasschuermann.com/writing/implementing-sph-in-2d#densityandpressure
    """

    for pi in particles:
        pi.rho = 0.0

        x = pi.pos[0] / width
        y = pi.pos[1] / height

        heater = 1.0 + 0.8 * math.sin(4 * math.pi * x + sim_time * 0.2)

        if y > 0.90:
            pi.t += DT * HEATING_RATE * heater

        if y < 0.25:
            pi.t -= DT * COOLING_RATE * (1 - y / 0.25)

        pi.t = clamp(pi.t, 0.0, 1.0)

        for pj in particles:
            rij = pj.pos - pi.pos
            r2 = rij.dot(rij)

            if r2 < HSQ:
                pi.rho += MASS * POLY6 * (HSQ - r2) ** 3

        pi.p = GAS_CONST * max(0.0, pi.rho - REST_DENS)


def compute_forces(particles: tuple[Particle, ...]):
    for pi in particles:
        pi.ht = 0.0
        f_press = np.zeros(2, dtype=np.float64)
        f_visc = np.zeros(2, dtype=np.float64)
        f_attract = np.zeros(2, dtype=np.float64)

        for pj in particles:
            if pi == pj:
                continue

            rij = pj.pos - pi.pos
            r = np.linalg.norm(rij)

            if 0 < r < H:
                direction = rij / r
                f_press += (
                    direction * MASS * (pi.p + pj.p) / (2.0 * pj.rho) * SPIKY_GRAD * (H - r) ** 2
                )
                f_visc += VISC * MASS * (pj.v - pi.v) / pj.rho * VISC_LAP * (H - r)
                q = 1 - r / H
                f_attract += direction * COHESION * q * (1 - q)
                pi.ht += HEAT_EXCHANGE * (pj.t - pi.t) * q**2

        f_drag = -DRAG * pi.v * pi.rho
        fgrav = G * pi.rho * (1 - (pi.t * 2))
        pi.f = f_press + f_visc + f_attract + fgrav + f_drag


def lamp_radius(y: float, width: float, height: float) -> float:
    """compute the radius of the lamp at some height y

    the values here
    """
    return width * np.interp(
        y / (height - 1),
        [0.0, 0.10, 0.80, 1.0],
        [0.1, 0.10, 0.42, 0.32],
    )


def step(particles: tuple[Particle, ...], width: int, height: int, sim_time: float):
    """

    Im 14 and this is deep:
        Like the moon, even when you are not whole you still shine,- -intrikist
    """
    compute_density_presure(particles, height, width, sim_time)
    compute_forces(particles)

    for p in particles:
        p.v += DT * (p.f / (p.rho))
        p.pos += DT * p.v

        center = (width - 1) / 2
        radius = lamp_radius(p.pos[1], width, height)

        left = center - radius
        right = center + radius

        if p.pos[0] < left:
            p.pos[0] = left
            p.v[0] *= -0.5

        elif p.pos[0] > right:
            p.pos[0] = right
            p.v[0] *= -0.5

        if p.pos[1] < 0:
            p.pos[1] = 0
            p.v[1] *= -0.5

        elif p.pos[1] > height - 1:
            p.pos[1] = height - 1
            p.v[1] *= -0.5


def render(win: curses.window, particles: tuple[Particle, ...], width: int, height: int):
    curses.curs_set(0)
    win.clear()
    D = np.zeros([width, height], dtype=np.float64)
    for p in particles:
        p.t = clamp(p.t + DT * p.ht, 0.0, 1.0)
        x_min = int(max(0, p.pos[0] - H))
        x_max = math.ceil(min(width, p.pos[0] + H))
        y_min = int(max(0, p.pos[1] - H))
        y_max = math.ceil(min(height, p.pos[1] + H))

        for x in range(x_min, x_max):
            for y in range(y_min, y_max):
                dx, dy = x - p.pos[0], y - p.pos[1]
                r2 = dx**2 + dy**2

                if r2 < HSQ:
                    D[x][y] += MASS * POLY6 * (HSQ - r2) ** 3

    frame = D > 0.2

    center = (width - 1) / 2

    for y in range(height):
        radius = lamp_radius(y, width, height) + 5

        left = max(0, math.ceil(center - radius))
        right = min(width - 1, math.floor(center + radius))

        # Remove fluid outside the lamp
        frame[:left, y] = False
        frame[right + 1 :, y] = False

        # Draw glass walls
        frame[left, y] = True
        frame[right, y] = True

        # Draw top and bottom
        if y == 0 or y == height - 1:
            frame[left : right + 1, y] = True

    for p in particles:
        frame[int(p.pos[0])][int(p.pos[1])] = True
    for i, y in enumerate(range(0, height - 3, 4)):
        for j, x in enumerate(range(0, width - 1, 2)):
            idx = int(D[x, y] / 0.08)
            win.addstr(i, j, get_braille(frame, (x, y)), curses.color_pair(50 + idx))

    win.refresh()


def main():
    curses.wrapper(cursed_main)


if __name__ == "__main__":
    main()
