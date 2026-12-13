"""CPU scene generator extracted from the archived V14 minimap experiment."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

COLORS = {1: (210, 220, 30), 2: (65, 65, 240)}
# Teal median from 440 isolated real training markers; diagnostic overlay colors stay separate.
RING_COLORS = {1: (172, 193, 123), 2: COLORS[2]}
PLAYER_SIZE = 17
BACKGROUND_PALETTE = [(25,25,25),(70,35,65),(40,30,90),(90,60,125),(100,50,60),(80,85,90),(25,50,35)]


def png_background(png, color=(25,25,25)):
    if png.ndim!=3 or png.shape[2]!=4:
        raise ValueError("Expected an aligned BGRA map PNG")
    alpha = png[:,:,3:4].astype(np.float32)/255
    background = (png[:,:,:3]*alpha+np.array(color)*(1-alpha)).astype(np.uint8)
    footprint = (png[:,:,3]>=128).astype(np.uint8)*255
    if not footprint.any():
        raise ValueError("Map PNG has no visible footprint")
    return background,footprint


def varied_background(png, color, rng):
    h,w = png.shape[:2]
    mode = rng.choice(["uniform","gradient","patches","texture"])
    field = np.full((h,w,3),color,np.float32)
    if mode=="gradient":
        other = np.array(rng.choice(BACKGROUND_PALETTE),np.float32)
        yy,xx = np.mgrid[:h,:w]
        angle = rng.uniform(0,2*np.pi)
        ramp = xx*np.cos(angle)+yy*np.sin(angle)
        ramp = ((ramp-ramp.min())/max(1,float(np.ptp(ramp))))[:,:,None]
        field = field*(1-ramp)+other*ramp
    elif mode=="patches":
        for _ in range(rng.randint(3,7)):
            cv2.circle(field,(rng.randrange(w),rng.randrange(h)),rng.randint(20,100),rng.choice(BACKGROUND_PALETTE),-1)
        field = cv2.GaussianBlur(field,(31,31),8)
    elif mode=="texture":
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0,12,(12,12,3)).astype(np.float32)
        field += cv2.resize(noise,(w,h),interpolation=cv2.INTER_CUBIC)
    return png_background(png,np.clip(field,0,255))[0],mode


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def agent_portraits():
    portraits = {1: [],2: []}
    for path in sorted(Path("data/reference/agent_minimap_portraits").glob("*.png")):
        portrait = read_image(path,cv2.IMREAD_UNCHANGED)
        if portrait.ndim!=3 or portrait.shape[2]!=4:
            raise ValueError(f"Expected a transparent portrait: {path}")
        portrait = cv2.resize(portrait,(13,13),interpolation=cv2.INTER_AREA)
        alpha = portrait[:,:,3:4].astype(float)/255
        for team in (1,2):
            sprite = np.zeros((PLAYER_SIZE,PLAYER_SIZE,4),np.uint8)
            cv2.circle(sprite,(8,8),8,(*RING_COLORS[team],255),-1)
            interior = sprite[2:15,2:15,:3]
            interior[:] = (portrait[:,:,:3]*alpha+interior*(1-alpha)).astype(np.uint8)
            portraits[team].append({"agent":path.stem,"sprite":sprite})
    if any(len(team)<5 for team in portraits.values()):
        raise ValueError("At least five named agent portraits are required")
    return portraits


def noisy_icon(sprite, rng):
    result = sprite.copy()
    sigma = rng.uniform(1.,3.) if rng.random()<.7 else 0.
    if sigma:
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0,sigma,(*sprite.shape[:2],1))
        visible = sprite[:,:,3]>0
        rgb = np.clip(sprite[:,:,:3].astype(float)+noise,0,255).astype(np.uint8)
        result[visible,:3] = rgb[visible]
    return result,sigma


def generate(asset: dict, seed: int, with_wall_mask=False):
    rng = random.Random(seed)
    image = asset["background"].copy()
    background_color = None
    background_mode = "provided"
    if "map_png" in asset:
        background_color = rng.choice(BACKGROUND_PALETTE)
        image,background_mode = varied_background(asset["map_png"],background_color,rng)
    h, w = image.shape[:2]
    labels, owner = np.zeros((h,w), np.uint8), np.zeros((h,w), np.uint16)
    wall_mask = np.zeros((h,w),np.uint8)
    scene = []
    def position():
        y, x = asset["positions"][rng.randrange(len(asset["positions"]))]
        return int(x), int(y)
    # Ability lines remain background, matching the manual labeling convention.
    if rng.random() < .25:
        start,end,team,thickness=position(),position(),rng.choice([1,2]),rng.randint(1,3)
        cv2.line(image,start,end,RING_COLORS[team],thickness)
        cv2.line(wall_mask,start,end,1,thickness)
    empty_scene = rng.random()<.15
    for team in (1, 2):
        remaining = 0 if empty_scene or rng.random() < .1 else rng.randint(1,5)
        roster = rng.sample(asset["sprites"][team],remaining)
        while remaining:
            base_x, base_y = position()
            group_size = min(remaining,rng.randint(2,3) if rng.random() < .35 else 1)
            remaining -= group_size
            for _ in range(group_size):
                x, y = base_x, base_y
                for attempt in range(20):
                    nx, ny = base_x+rng.randint(-8,8), base_y+rng.randint(-8,8)
                    if 0 <= nx < w and 0 <= ny < h and asset["mask"][ny,nx]:
                        x, y = nx, ny
                        break
                portrait = roster.pop()
                scene.append({"kind": "player", "team": team, "x": x, "y": y, **portrait})
    for _ in range(rng.randint(0,6)):
        if asset["negatives"]:
            x, y = position()
            scene.append({"kind": "ability", "team": 0, "x": x, "y": y, "sprite": rng.choice(asset["negatives"])})
    rng.shuffle(scene)
    players = [item for item in scene if item["kind"]=="player"]
    attackers = [item for item in players if item["team"]==2]
    carrier = rng.choice(attackers) if len(attackers)>2 else None
    for item in players:
        item["has_spike"] = item is carrier
        isolated = all((item["x"]-other["x"])**2+(item["y"]-other["y"])**2 >= 24**2 for other in players if other is not item)
        item["direction_degrees"] = rng.randrange(360) if isolated and rng.random()<.6 else None
    full_scene = []
    for identifier, item in enumerate(scene, 1):
        sprite = item["sprite"]
        size = PLAYER_SIZE if item["kind"] == "player" else rng.randint(18,28)
        sprite = cv2.resize(sprite, (size,size), interpolation=cv2.INTER_LINEAR)
        noise_sigma = 0.
        if item["kind"]=="player":
            sprite,noise_sigma = noisy_icon(sprite,rng)
        x0, y0 = item["x"]-size//2, item["y"]-size//2
        x1, y1, x2, y2 = max(0,x0), max(0,y0), min(w,x0+size), min(h,y0+size)
        patch = sprite[y1-y0:y2-y0,x1-x0:x2-x0]
        alpha = patch[:,:,3:4].astype(float)/255
        image[y1:y2,x1:x2] = (patch[:,:,:3]*alpha + image[y1:y2,x1:x2]*(1-alpha)).astype(np.uint8)
        visible = patch[:,:,3] >= 128
        labels[y1:y2,x1:x2][visible] = item["team"]
        owner[y1:y2,x1:x2][visible] = identifier
        wall_mask[y1:y2,x1:x2][visible] = 0
        angle = item.get("direction_degrees")
        if angle is not None:
            radians = np.deg2rad(angle)
            direction = np.array([np.cos(radians),np.sin(radians)])
            perpendicular = np.array([-direction[1],direction[0]])
            center = np.array([item["x"],item["y"]])
            triangle = np.rint([center+direction*11,center+direction*8+perpendicular*1.5,center+direction*8-perpendicular*1.5]).astype(np.int32)
            arrow = np.zeros((h,w),np.uint8)
            cv2.fillConvexPoly(arrow,triangle,255)
            arrow_visible = arrow>0
            image[arrow_visible] = RING_COLORS[item["team"]]
            labels[arrow_visible] = item["team"]
            owner[arrow_visible] = identifier
            wall_mask[arrow_visible] = 0
        if item.get("has_spike",False):
            # shortcut: approximate the supplied tiny spike badge; calibrate from larger carrier crops.
            center = np.array([item["x"],item["y"]])
            triangle = center+np.array([[-11,3],[-2,3],[-7,11]],np.int32)
            spike = np.zeros((h,w),np.uint8)
            cv2.fillConvexPoly(spike,triangle,255)
            badge = spike>0
            image[badge] = (60,205,215)
            cv2.fillConvexPoly(image,center+np.array([[-8,5],[-4,5],[-7,8]],np.int32),(45,65,65))
            labels[badge] = 2
            owner[badge] = identifier
            wall_mask[badge] = 0
        placed_area = int(np.count_nonzero(owner==identifier))
        full_scene.append({"id": identifier, "kind": item["kind"], "team": item["team"], "agent":item.get("agent"),"has_spike":item.get("has_spike",False),"direction_degrees":angle,"icon_noise_sigma":noise_sigma,"center_px": [item["x"], item["y"]], "sprite_size_px":size, "placed_area": placed_area})
    for item in full_scene:
        item["visible_area"] = int((owner == item["id"]).sum())
    if rng.random() < .6:
        image = cv2.GaussianBlur(image, (3,3), rng.uniform(.2,.7))
    if rng.random() < .5:
        factor = rng.uniform(.88,.98)
        small = cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
        image = cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    image = np.clip(image.astype(float)*rng.uniform(.85,1.15), 0,255).astype(np.uint8)
    contrast_scale, contrast_gray = 1., None
    if rng.random() < .3:
        contrast_scale, contrast_gray = rng.uniform(.35,.7), rng.randint(128,235)
        image = cv2.addWeighted(image,contrast_scale,np.full_like(image,contrast_gray),1-contrast_scale,0)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55,95)])
    if not ok:
        raise RuntimeError("Synthetic JPEG encoding failed")
    result=(cv2.imdecode(encoded, cv2.IMREAD_COLOR), labels, {"full_scene": full_scene, "visible_labels": "mask.png", "seed": seed, "background_bgr":background_color, "background_mode":background_mode, "contrast_scale":contrast_scale, "contrast_gray":contrast_gray})
    return (*result,wall_mask) if with_wall_mask else result

def ability_sprite():
    # A geometric test marker with a transparent center.
    sprite = np.zeros((15, 15, 4), np.uint8)
    cv2.polylines(sprite, [np.array([(7, 1), (13, 7), (7, 13), (1, 7)])],
                  True, (205, 95, 220, 255), 2)
    return sprite


def prepare_assets(map_name):
    if map_name not in available_maps():
        raise ValueError(f"Uncalibrated map: {map_name}")
    png = read_image(Path("data/reference/map_png/aligned") / f"{map_name}.png",
                     cv2.IMREAD_UNCHANGED)
    background, mask = png_background(png)
    return {"background": background, "map_png": png, "mask": mask,
            "positions": np.argwhere(mask > 0), "sprites": agent_portraits(),
            "negatives": [ability_sprite()]}


def available_maps():
    return sorted(p.stem for p in Path("data/reference/map_png/aligned").glob("*.png"))


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, choices=available_maps())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image, labels, truth, walls = generate(prepare_assets(args.map), args.seed, True)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, pixels in [("image.png", image), ("mask.png", labels), ("walls.png", walls)]:
        save_image(args.output / name, pixels)
    truth["map"] = args.map
    (args.output / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
