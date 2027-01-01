"""Compare the first pedal divergence in each discordant 008 route."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.experiment008 import clusters, conflict_time

REGRESSIONS = [1100, 1127, 1134, 1155, 1158]
RECOVERED = [1107, 1108, 1109, 1117, 1159, 1173, 1182, 1185, 1197]


def inspect(root, seed):
    with np.load(root / "predictive" / f"{seed}.npz") as a, np.load(root / "steering" / f"{seed}.npz") as b:
        for d in (a, b):
            np.testing.assert_allclose(d["requested"], d["applied"], atol=1e-6)
        i = int(np.flatnonzero(a["requested"][:, 1] != a["assisted"][:, 1])[0])
        delta = np.max(np.abs(a["requested"][:i]-b["requested"][:i]))

        j = int(np.flatnonzero(a["brake"])[0])
        v, lat, heading = a["state"][j]
        old, new = [clusters(a["lidar"][k]) for k in (j-2, j)]
        matches = []
        for x, y in new:
            px, py = min(old, key=lambda p: (p[0]-x-.2*v)**2+(p[1]-y)**2)
            vx, vy = (x-px)/.2, (y-py)/.2
            if x >= 2 and abs(y) >= 1.5 and abs(vx+v) <= 10 and 2 <= abs(vy) <= 13 and y*vy < 0 and vx < -1:
                matches.append((conflict_time(x,y,vx,vy), x,y,vx,vy,px,py))
        t,x,y,vx,vy,px,py = min(matches)
        np.testing.assert_allclose(t,a["lidar_ttc"][j])
        traffic = a["traffic"]
        nearby = traffic[traffic[:,0]==j]
        closest = min(nearby, key=lambda r: np.hypot(r[1]-x,r[2]-y))
        def reuse(point):
            u,w = point
            return min(old,key=lambda p: (p[0]-u-.2*v)**2+(p[1]-w)**2)==(px,py)
        failed = a if seed in REGRESSIONS else b
        hit = int(np.flatnonzero(failed["crash"])[0])
        k = min(i+4,len(a["state"])-1,len(b["state"])-1)
        return dict(seed=seed, failure="008" if seed in REGRESSIONS else "steering",
                    trigger=j, first_change=i, crash_step=hit, speed=v, lateral=lat,
                    lane_heading_error=heading, previous_clusters=len(old), clusters=len(new),
                    uses=sum(map(reuse,new)), x=x,y=y,vx=vx,vy=vy,ttc=t,
                    center_distance=np.hypot(closest[1]-x,closest[2]-y),
                    simulator_vx=closest[3], simulator_vy=closest[4], simulator_ttc=closest[5],
                    steering_pedal=b["applied"][i,1], predictive_pedal=a["applied"][i,1],
                    steering_speed_after=b["state"][k,0], predictive_speed_after=a["state"][k,0],
                    prior_delta=delta, active_steps=int(a["brake"].sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (args.root / "divergences.csv").open("w", newline="") as stream:
        for seed in REGRESSIONS + RECOVERED:
            row = inspect(args.root, seed)
            if seed == REGRESSIONS[0]:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow({k:round(float(v),4) if isinstance(v,np.floating) else v for k,v in row.items()})
