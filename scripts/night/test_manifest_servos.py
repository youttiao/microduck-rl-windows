import sys
sys.path.insert(0, r"D:\duck\repos\microduck_rl\src")
from mjlab_microduck.publish import manifest as m
from mjlab_microduck.publish.cli import _servos_for

print("SERVOS:", m.SERVOS)
# 1) default is xl330
mf = m.build_manifest(name="x", kind="perpetual", description="d")
print("default robot:", mf["robot"])
assert mf["robot"]["servos"] == "xl330"

# 2) explicit hd1910
mf2 = m.build_manifest(name="x", kind="perpetual", description="d", servos="hd1910")
assert mf2["robot"]["servos"] == "hd1910", mf2["robot"]
print("explicit hd1910 ok:", mf2["robot"]["servos"])

# 3) case/spacing tolerated
print("HD1910 upper:", m.build_manifest(name="x",kind="perpetual",description="d",servos="HD1910")["robot"]["servos"])

# 4) a typo is refused
try:
    m.build_manifest(name="x", kind="perpetual", description="d", servos="hd-1910")
    print("FAIL: typo accepted")
except m.ManifestError as e:
    print("typo refused:", str(e)[:70])

# 5) inference from task id
print("infer -HD1910:", _servos_for(None, "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"))
print("infer xl330  :", _servos_for(None, "Mjlab-Velocity-Flat-MicroDuck"))
print("infer none   :", _servos_for(None, None))
assert _servos_for(None, "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910") == "hd1910"

# 6) validate_manifest accepts both and refuses nonsense
m.validate_manifest(mf2)
try:
    bad = dict(mf); bad["robot"] = {**mf["robot"], "servos": "xl-330"}
    m.validate_manifest(bad); print("FAIL: bad servos accepted")
except m.ManifestError as e:
    print("validate refuses bad servos:", str(e)[:60])
print("ALL OK")
