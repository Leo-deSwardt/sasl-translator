#This file is used to handle all the blender .glb models and their animations.

import json
import struct

import cv2
import numpy as np


COMPONENT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2",
             5125: "u4", 5126: "f4"}
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

# When an accessor is marked "normalized", whole numbers stand in for a
# fraction and have to be divided back down. Blender writes skin weights as
# plain floats by default so this never fires on an ordinary export, but a
# weight of 255 where 1.0 was meant tears the mesh apart, and the cause is not
# obvious when it happens.
NORMALISE = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


class Model:
    def __init__(self, path):
        with open(path, "rb") as handle:
            data = handle.read()

        if data[:4] != b"glTF":
            raise ValueError(str(path) + " is not a .glb file")
        offset = 12
        self.binary = None
        while offset < len(data):
            length, kind = struct.unpack("<I4s", data[offset:offset + 8])
            chunk = data[offset + 8:offset + 8 + length]
            if kind == b"JSON":
                self.gltf = json.loads(chunk)
            elif kind == b"BIN\x00":
                self.binary = chunk
            offset = offset + 8 + length

        # Reading the same numbers back out of the file on every frame was by
        # far the slowest thing this class did. Both caches are filled on
        # first use and never change after that.
        self._accessors = {}
        self._channels = {}

        self._parents = {}
        for index, node in enumerate(self.gltf["nodes"]):
            for child in node.get("children", []):
                self._parents[child] = index

        self._read_skin()
        self._read_meshes()
        self._find_hands()


    def _accessor(self, index):
        if index in self._accessors:
            return self._accessors[index]

        access = self.gltf["accessors"][index]

        if "sparse" in access:
            raise ValueError("this model uses sparse accessors, which this "
                             "reader does not handle. Re-export from Blender "
                             "with compression turned off.")

        view = self.gltf["bufferViews"][access["bufferView"]]
        width = COUNT[access["type"]]
        kind = np.dtype("<" + COMPONENT[access["componentType"]])

        # Interleaved data would need reading with a step rather than straight
        # through. Blender does not write it for these attributes, so say so
        # plainly rather than returning quietly wrong numbers.
        stride = view.get("byteStride")
        if stride is not None and stride != width * kind.itemsize:
            raise ValueError("this model stores its data interleaved, which "
                             "this reader does not handle.")

        start = view.get("byteOffset", 0) + access.get("byteOffset", 0)
        values = np.frombuffer(
            self.binary,
            dtype=kind,
            count=access["count"] * width,
            offset=start,
        )
        if width > 1:
            values = values.reshape(access["count"], width)
        values = np.array(values)

        if access.get("normalized"):
            divisor = NORMALISE.get(access["componentType"])
            if divisor:
                values = values.astype(np.float32) / divisor

        self._accessors[index] = values
        return values

    def _read_skin(self):
        skins = self.gltf.get("skins")
        if not skins:
            raise ValueError("this model has no skeleton, so it cannot be posed")
        skin = skins[0]
        self.joints = skin["joints"]
        self.inverse_bind = self._accessor(
            skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    def _read_meshes(self):
        self.pieces = []
        for node in self.gltf["nodes"]:
            if "mesh" not in node or "skin" not in node:
                continue
            for part in self.gltf["meshes"][node["mesh"]]["primitives"]:
                attributes = part["attributes"]
                self.pieces.append((
                    self._accessor(attributes["POSITION"]),
                    self._accessor(attributes["JOINTS_0"]),
                    self._accessor(attributes["WEIGHTS_0"]),
                    self._accessor(part["indices"]).reshape(-1, 3),
                ))
        if not self.pieces:
            raise ValueError("this model has no skinned mesh to draw")

        self.triangles = []
        start = 0
        for points, _, _, faces in self.pieces:
            self.triangles.append(faces + start)
            start = start + len(points)
        self.triangles = np.concatenate(self.triangles)

    def _find_hands(self):
        names = [self.gltf["nodes"][n].get("name", "") for n in self.joints]

        def pick(side):
            return [i for i, name in enumerate(names)
                    if (" " + side + " ") in name
                    and ("Finger" in name or "Hand" in name)]

        for side, label in [("R", "right"), ("L", "left")]:
            chosen = pick(side)
            weights = []
            for _, bones, strength, _ in self.pieces:
                mask = np.isin(bones, chosen).astype(np.float32)
                weights.append((strength * mask).sum(axis=1))
            setattr(self, label + "_hand",
                    np.concatenate(weights) > 0.5 if chosen else None)

    # --- posing -----------------------------------------------------------

    def animation_names(self):
        return [a.get("name", "animation " + str(i))
                for i, a in enumerate(self.gltf.get("animations", []))]

    def duration(self, animation):
        longest = 0.0
        for sampler in self.gltf["animations"][animation]["samplers"]:
            access = self.gltf["accessors"][sampler["input"]]
            if "max" in access:
                longest = max(longest, float(access["max"][0]))
            else:
                # The spec says every animation input carries a max, but a
                # file written by hand or by an older tool may not, and
                # reading the last keyframe time costs nothing once cached.
                times = self._accessor(sampler["input"])
                if len(times):
                    longest = max(longest, float(times[-1]))
        return longest

    def _animation_channels(self, animation):
        """Everything needed to pose one animation, worked out once."""
        if animation in self._channels:
            return self._channels[animation]

        built = []
        source = self.gltf["animations"][animation]

        for channel in source["channels"]:
            node = channel["target"].get("node")
            if node is None:
                continue

            path = channel["target"]["path"]
            sampler = source["samplers"][channel["sampler"]]

            times = self._accessor(sampler["input"])
            values = self._accessor(sampler["output"])
            interpolation = sampler.get("interpolation", "LINEAR")

            # CUBICSPLINE stores three numbers per keyframe: the incoming
            # tangent, the pose, then the outgoing tangent. Keeping only the
            # middle one draws a straight line between keyframes instead of a
            # curve, which is close enough, and far better than reading the
            # tangents as though they were poses.
            if interpolation == "CUBICSPLINE":
                values = values[1::3]
                interpolation = "LINEAR"

            built.append((node, path, times, values, interpolation))

        self._channels[animation] = built
        return built

    def _pose_at(self, animation, moment):
        pose = {}
        if animation is None:
            return pose

        for node, path, times, values, interpolation in \
                self._animation_channels(animation):

            if len(times) == 1:
                pose[(node, path)] = values[0]
                continue

            # STEP holds each keyframe until the next one arrives rather than
            # easing between them, so there is nothing to blend.
            if interpolation == "STEP":
                index = int(np.searchsorted(times, moment, side="right")) - 1
                pose[(node, path)] = values[
                    min(max(index, 0), len(values) - 1)]
                continue

            after = int(np.searchsorted(times, moment))
            after = min(max(after, 1), len(times) - 1)
            before = after - 1
            span = times[after] - times[before]
            blend = 0.0 if span == 0 else float(
                (moment - times[before]) / span)
            blend = min(max(blend, 0.0), 1.0)

            earlier = values[before]
            later = values[after]

            # A quaternion and its negative describe the same rotation, and
            # exporters flip the sign between keyframes often enough to
            # matter. Blending across a flip turns the bone the long way
            # round, and when the two are exact opposites the blend lands on
            # zero and the normalise below divides by nothing. Either way it
            # shows up as fingers bent into shapes nobody posed.
            if path == "rotation" and float(np.dot(earlier, later)) < 0:
                later = -later

            value = earlier * (1 - blend) + later * blend
            if path == "rotation":
                value = value / np.linalg.norm(value)
            pose[(node, path)] = value
        return pose

    def _local(self, node, pose):
        source = self.gltf["nodes"][node]
        move = pose.get((node, "translation"),
                        source.get("translation", [0, 0, 0]))
        turn = pose.get((node, "rotation"),
                        source.get("rotation", [0, 0, 0, 1]))
        size = pose.get((node, "scale"), source.get("scale", [1, 1, 1]))

        x, y, z, w = turn
        spin = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        matrix = np.eye(4)
        matrix[:3, :3] = spin * np.array(size)
        matrix[:3, 3] = move
        return matrix

    def _skeleton(self, pose):
        placed = {}
        def walk(node, parent):
            here = parent @ self._local(node, pose)
            placed[node] = here
            for child in self.gltf["nodes"][node].get("children", []):
                walk(child, here)
        roots = [i for i in range(len(self.gltf["nodes"]))
                 if i not in self._parents]
        for root in roots:
            walk(root, np.eye(4))
        return placed

    def points_at(self, animation, moment):
        """Where every point of the mesh sits at this moment."""
        placed = self._skeleton(self._pose_at(animation, moment))
        bones = np.stack([placed[n] @ self.inverse_bind[i]
                          for i, n in enumerate(self.joints)])

        moved = []
        for points, attached, strength, _ in self.pieces:
            blended = np.einsum("vjab,vj->vab", bones[attached], strength)
            padded = np.concatenate([points, np.ones((len(points), 1))], axis=1)
            moved.append(np.einsum("vab,vb->va", blended, padded)[:, :3])
        return np.concatenate(moved)


# --- drawing --------------------------------------------------------------

LIGHT = np.array([0.3, 0.5, 1.0])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def draw(points, triangles, size=480, focus=None, zoom=2.2,
         background=(15, 15, 18), tint=(0.80, 0.87, 0.98)):
    view = points.copy()

    if focus is not None and focus.sum() > 0:
        chosen = view[focus]
        low, high = chosen.min(axis=0), chosen.max(axis=0)
        middle = (low + high) / 2
        span = max(high - low) * zoom
    else:
        low, high = view.min(axis=0), view.max(axis=0)
        middle = (low + high) / 2
        span = max(high - low) / 0.85

    scale = size / max(span, 1e-6)
    view = (view - middle) * scale
    flat = np.stack([view[:, 0] + size / 2, size / 2 - view[:, 1]], axis=1)
    depth = view[:, 2]

    corners = flat[triangles]
    distance = depth[triangles].mean(axis=1)

    edge1 = points[triangles[:, 1]] - points[triangles[:, 0]]
    edge2 = points[triangles[:, 2]] - points[triangles[:, 0]]
    facing = np.cross(edge1, edge2)
    length = np.linalg.norm(facing, axis=1)
    length[length == 0] = 1
    facing = facing / length[:, None]
    side1 = corners[:, 1] - corners[:, 0]
    side2 = corners[:, 2] - corners[:, 0]
    visible = (side1[:, 0] * side2[:, 1] - side1[:, 1] * side2[:, 0]) < 0
    corners, distance, facing = (corners[visible], distance[visible],
                                 facing[visible])

    brightness = np.clip(facing @ LIGHT, 0, 1) * 0.75 + 0.25
    order = np.argsort(distance)
    corners, brightness = corners[order], brightness[order]

    picture = np.full((size, size, 3), background, dtype=np.uint8)
    shapes = corners.astype(np.int32)
    for i in range(len(shapes)):
        level = brightness[i] * 255
        cv2.fillConvexPoly(picture, shapes[i],
                           (int(level * tint[0]), int(level * tint[1]),
                            int(level * tint[2])))
    return picture