# Articulation: give the moving parts their joints, then hand off

The object in original/original.glb is already split into parts. Each part is one mesh object in
candidate.blend, named after the part. The split can miss a part of the part list; create such a part
first (see "Parts the split missed"). Give every part that can move a joint: its type, its axis and
origin, and its range. Make sure each moving part can move through its range without passing through
the other parts. Then hand off the reviewed GLB. The deliverable is that GLB, with the joints inside it.
It is not a report. Finish when the joints are reviewed and correct, not when the clock runs out.

## Inputs

- input/parts.json describes the split. parts has one entry per part: name (the object's name),
  parent (the part it is attached to; the base comes first and has none), joint_guess (revolute,
  prismatic, fixed or unknown, from the part list), axis_hint, faces, confidence, pieces (how many
  connected pieces the part's surface is in) with largest_piece (the share of its area in the largest), and
  two boxes in W:
  aabb (min, max, center, extent) and obb (center, axes as rows with the longest first, extents along
  those axes, and the 8 corners). The base's joint_guess is always fixed; it does not mean a fixed
  base. Only entries with status found have an object. The others have name null and come last.
  seams has one entry per pair of parts that touch: the edge count, length and center of the cut, up
  to 4 straight lines fitted to it (p0, p1, a unit direction, length, inlier_share and the mean normal
  of each side along that line), and the mean normal of each side along the whole seam. The seam lines
  are the candidates for hinge axes.
- input/manifest.json, the photos and masks under input/, and the previews of the split object in
  original/previews/.
- candidate.blend starts as original/original.glb loaded with Blender's glTF importer. Blender world
  coordinates are frame W: x right, y down and z forward, as seen from the camera of view 0. Every
  coordinate in parts.json is in W, and set_joint takes W too.

Read /work/run_budget.json at launch. The budget is 900 seconds, and the recorded deadline is
authoritative. It is a ceiling, not a target. The budget counts reasoning, edits, set_joint, add_part,
move_faces and the review renders; export_glb and simulate do not count. Save a packed .blend after each geometry change
and let the helpers export it.

## Rules carried over from refinement

Keep the native origin, orientation and numeric scale. Never move, rotate, scale or rename a part
object: the joints name the objects, and the parts as they are now are the rest pose (every joint at 0)
that the photos show. Keep every part visible, because hidden objects are not exported. Batch
compatible edits. Before another revision of a reviewed candidate, call checkpoint on its receipt with
the open defect. If a change makes the result worse, go back to the earlier reviewed candidate. Do not
write new validation, rendering or report scripts; use the helpers.

## Joints

Use set_joint for every joint. It stores the joint in candidate.blend as the object's custom property
harpor_joint, and export_glb puts it in the GLB. Do not write that property yourself. When you join
objects, make the part's object the active one, so that its name and its joint stay. A copy of a part
keeps the part's harpor_joint; remove it from the copy with set_joint --child COPY --remove.

Your Blender scripts open candidate.blend and save it again. To go back to a reviewed candidate, start
an empty scene (bpy.ops.wm.read_factory_settings(use_empty=True)), import its GLB from checkpoints/ or
exports/, pack the images (bpy.ops.file.pack_all()) and save the scene as /work/candidate.blend. The
importer brings back each part's harpor_joint; check the joint count with export_glb. Never import a GLB
into a scene that still holds the parts: the new objects get names such as lid.001, and the joints name
the old ones.

- Compute every origin and axis in Python from input/parts.json: the seam lines and the boxes. Never
  guess a coordinate and never read one off an image.
- A door turns about the seam line on its hinged side: origin = that line's p0, axis = its direction.
  The hinge is on the side away from the handle; the photos show which side that is.
- A lid turns about the seam line along its back edge. The back is the side away from the latch and
  from the front of the object; the photos show which side that is. A laptop screen turns about the
  seam line where it meets the base.
- A drawer front is a thin panel. It slides along the axis of its obb with the smallest extent (the
  last row of axes), pointing out of the body (away from the body's center). Its upper limit is the
  depth it can travel, at most about 0.8 of the body's extent along that axis. Do not take the slide
  axis from the seam's mean normals: along a closed seam loop they cancel out, and what is left can
  point anywhere. The normals of a single seam line are a better check.
- A wheel turns about its axle: origin = the centre of the wheel (the centre of its round face, in the
  middle of its width), axis = the axle, the normal of the wheel's flat side. Its range is a full turn,
  lower -3.14159 and upper 3.14159, and so is the swivel of a caster's fork. With a full turn, the
  host's exports let the part turn freely, and the host gives each wheel a round collision shape: a
  cylinder on the axle, as high as the axle is above the floor. A wheel with a smaller range is held
  in place, and the object does not roll.
- A swivel caster's fork turns about a vertical axis through its mount on the frame (the top plate or
  kingpin of the fork), not through the wheel's axle. On a real caster the axle trails behind the
  swivel axis by a short distance, often a third of the wheel's radius, so that the wheel follows the
  push. Take the swivel origin from the top of the fork, and the wheel's origin from the wheel.
- The axles of the fixed wheels are parallel and horizontal, across the direction in which the
  object rolls. Compute them from the wheels' round faces, and give the fixed wheels one axis.
- Only the wheels touch the floor. Which faces belong to a wheel, and which to its fork or bracket, is
  in "Wheels and casters" below.
- Choose the sign so that the part opens away from the body. For a revolute joint with origin o and
  axis a, let r be the part's center minus o, and n the unit vector from the body's center toward the
  part's center. If (a x r) . n < 0, use -a. If the photos show the part closed, the range is
  [0, upper]. If they show it open, as with an open laptop, the way back to closed is negative: set
  lower to minus the angle (or distance) from the photographed pose to closed, and upper to how much
  further it opens (0 if it cannot open further).
- The range must hold 0: lower <= 0 <= upper, in radians (revolute) or meters (prismatic), with
  lower < upper. A door or lid usually opens 1.5 to 2 rad; use what the photos and the object allow.
- A part that cannot move gets a fixed joint to the part it is attached to. Give the base
  --parent world --type fixed only when the object is fixed in place (built in, or fixed to a wall or a
  floor). A free-standing object keeps a free base: leave the base without a joint.
- Set the joints from the base outward: first the parts attached to the base, then the parts attached
  to those parts. A joint whose parent is neither the base nor a part with a joint makes that parent a
  second root. set_joint refuses that once another joint is set, and it prints the root, which must be
  the base. It also refuses a cycle. A refused change is undone.

## Geometry for the joints

Change the geometry only where the joints need it. A drawer is only its front panel after the split,
and the body has a flat cap where the drawer was cut out: a fan of faces inside the drawer's seam
loop. To let the drawer slide as a real drawer, cut a cavity into the body and keep the body closed.
In bmesh: delete the body's cap faces inside the drawer's seam loop, extrude the boundary edges of the
hole (bmesh.ops.extrude_edge_only), move the new vertices into the body, against the slide axis, by the
depth the drawer travels, close the back with bmesh.ops.holes_fill, and recalculate the normals
(bmesh.ops.recalc_face_normals). Then build a tray with five faces (open at the top) behind the
drawer front, a little smaller than the opening, and join it to the drawer object. A new object
parented to a part's object also moves with that part in every export, so the tray may be its own
object parented to the drawer, without a joint. Give new faces the material of the part they belong
to. Faces that the split put in the wrong part are moved with move_faces, and a part that the split
missed is made with add_part (the next three sections), never by hand. Do not refine textures or shapes
elsewhere.

## Parts the split missed

The split can miss a part of the part list, or find fewer of a part than the list counts. Such a part
has no object. Its requirement in input/parts.json has part null and status not_found, and two fields
that say what to make: reserve, the name that the part's object must get, and parent, the part it is
attached to. When the parent part has several copies (the forks of five casters), parents lists them
all; the part may hang on any of them, so give each copy the one it touches. The part's surface is
still inside another object, most often the parent. The host's
check fails the requirement (part_missing) until a mesh object with the reserve name exists, and then
checks its joint as any other part's. A job can also skip the split: candidate.blend then holds one
part object, the base, and every other part of the list has a reserve. Create every such part
before you set the joints:

1. Find the part. Look at the photos and at original/previews/, and find where it is on the mesh, in
   W. input/manifest.json has K and w2c of each view, so a point in W can be projected into a photo
   to check it.
2. Choose its faces with Python, on the mesh of the object that holds them (the source). Use a rule
   that fits the shape of this part: the faces on one side of a plane, inside a box, within a
   distance of an axis, facing one way, or the connected region inside a ring of sharp edges. Compute
   it from the mesh and from input/parts.json. Never read a coordinate off an image.
3. Cut it out with add_part --name RESERVE [--source OBJECT] and one of two selections:
   - --faces FILE: a .npy file under /work with the polygon indices of the source object (numpy.save
     of an integer array, or of one bool per polygon). The indices are those of the mesh in the saved
     candidate.blend, so save the scene before you compute them and do not change the source's mesh
     before add_part runs. This works for a part of any shape.
   - --plane PX PY PZ NX NY NZ, 1 to 6 times, with --seed X Y Z, all in W: the part is on the side
     of every plane that its normal points to, and of those faces the connected piece nearest the
     seed, a point on the part. The source is cut along the planes, so the edge is straight. Use it
     when the part ends at flat boundaries.
   --source defaults to the requirement's parent. add_part keeps the UVs and materials of the faces,
   closes the cut openings of both objects and saves candidate.blend. It refuses an empty selection
   and one that holds the whole source.
4. Check the cut. add_part prints the part's face count, its share of the source's and of the
   object's area, its box in W and the number of connected pieces. More than one piece, or a share or
   box that does not fit the part in the photos, means the selection is wrong. Then run
   review --tint RESERVE, which renders the object with the new part in one flat color, and compare
   it with the photos.
5. A wrong cut is taken back by copying the file that add_part names (add_part/NNN_before.blend) over
   candidate.blend. Then cut again.
6. Give the new part its joint with set_joint, as for every part. A part you created has no seam in
   input/parts.json: its hinge line lies on the cut, so fit a line to the edge where the part meets
   its source. When a missing part is attached to another missing part, create the parent first and
   cut the child from the right source.

When the photos show that the object does not have the part at all, cut nothing for it, and name it in
a limitation. The check will still report it as missing.

## Parts the split got wrong

The split can also put surface in the wrong part: one part object that holds the surface of two
parts, a part with a piece of its neighbour, or a part whose rest is still in the body. A joint on
such a part moves the wrong surface. Check every part before you set the joints:

1. Look at the parts. review --tint NAME (up to 4 names) renders those parts in one flat color each;
   compare with the photos. In input/parts.json, a part with pieces above 1 and largest_piece well
   under 1 is in several pieces, which often means it holds the surface of two things.
2. Choose the faces that are in the wrong object, as for add_part: with Python on the mesh of the
   object that holds them now, by a rule that fits their shape.
3. Move them with move_faces --from HOLDER --to OWNER and --faces FILE, or --plane ... --seed X Y Z
   (the same selections as add_part). Both are part objects; either may be the body. The two objects
   are cut and closed again as one surface, so the seam between them moves and neither keeps faces
   inside it. Both keep their names and joints.
4. Check the move: move_faces prints the faces moved and, per object, its faces and connected
   pieces. Then run review --tint on both.
5. A wrong move is taken back by copying the file that move_faces names (move_faces/NNN_before.blend)
   over candidate.blend.

When a part object holds two parts of the list and one of them is missing (it has a reserve), cut
that one out of the object with add_part --source OBJECT.

## Wheels and casters

A wheel's part holds the round wheel only: the tire, the rim and the hub. The parts that hold a wheel
do not turn with it:
- A fixed wheel sits in a bracket: two side plates beside the wheel and a top plate above it, fixed to
  the frame. The bracket and the axle bolt stay in the frame, which is the wheel's parent.
- A swivel caster's fork (its side plates, its top plate and its kingpin) and the axle bolt are the
  fork's part, which turns about the swivel. Only the wheel turns about the axle.

The split often gets this wrong, and so does a cut by planes or by a box. When bracket or fork plates
are in the wheel's part, they turn with the wheel. When a piece of the tire is in the frame or the
fork, the wheel has a gap and is not round. The physics does not show either error, because the wheel
collides as a cylinder on its axle. The host's check measures every wheel (simulate runs it too) and
reports these findings, each with what to move:
- wheel_extra_surface: the wheel's part holds surface that is not part of its round shape, such as
  bracket or fork plates.
- wheel_surface_elsewhere: another part holds surface of the wheel's round shape where the wheel has a
  gap.
- wheel_axis_tilted and wheel_off_centre: the joint's axis is not the wheel's own axle, or does not
  pass through its centre, so the wheel wobbles as it turns.
- wheel_gap (report only): part of the wheel is missing and no part holds it.
The first four fail the wheel's requirement. Do these steps for every wheel, before you set its joint:

1. Find the wheel's axle a (a unit vector) and its centre c. Use the vertices of the wheel's part and
   the vertices of the holder (the frame or the fork) near the wheel. Divide the circle around the axle
   into 36 sectors of 10 degrees. In each sector, take the largest distance of a vertex from the axle;
   the radius r is the median of the 36 values, so that a top plate or a gap changes only a few sectors.
2. For each face, let p be its centre, s = (p - c) . a its distance along the axle, and
   d = |p - c - s a| its distance from the axle. A wheel is a round shape: at the s and d of each of
   its faces, it has faces in most of the 36 sectors, all the way around the axle. A plate does not: at
   its s and d, it is in a few sectors only. So a face belongs to the wheel when it is nearer the axle
   than 0.4 r (the hub), or when it is no further than 1.05 r and the wheel has faces within 0.04 r
   along the axle and 0.1 r away from it in at least 22 of the 36 sectors.
3. Move the holder's faces that belong to the wheel to the wheel, and the wheel's faces that do not
   belong to it to the holder, with move_faces --faces. When the split missed the wheel, cut it out
   with add_part --faces and the same rule.
4. Check the wheel with simulate: its wheel findings name the radius, the width and the centre line
   that the host measured. Run review --tint on the wheel and its holder, with a --detail close-up of
   the wheel, and compare them with the photos. review_articulation --states 5 turns a full-turn joint
   in quarter turns; with fewer states, the first and the last state of a full turn show the same pose.
5. When part of the wheel is missing and no part holds it (wheel_gap), the reconstruction did not
   capture it. Leave the wheel as it is, and name it in a limitation when you finish.

## Review

Run review_articulation after the joints are set. It needs at least one revolute or prismatic
joint. It exports the scene and moves every joint from lower to upper (all joints at once), renders each
state under every input camera and 2 orbit views, and reports, per moving part and state, the share of
its surface samples that lie inside another part, the largest depth among them, and the part that
holds the most of them. Penetration shallower than 0.5% of the object's size (or a quarter of a thin
part's thickness) is not counted, so touching cut faces do not show up. A part that passes through a
thin wall of a larger part may show only in the renders. The check needs closed meshes. It closes
small holes in its own copy of each part, but review_articulation warns when a part has a larger hole,
and the numbers of the parts that move into it are then uncertain. So keep the body closed. The host's
check lets a part overlap the part it is joined to (a wheel in its fork, a fork on the frame) as much
as it does at rest, up to 5% of its surface, because the reconstruction fuses such parts; only motion
that pushes it deeper counts. review_articulation still shows that overlap. Inspect the sheet with the photos. Fix any penetration: a
hinge on the wrong side, a sign that swings the part into the body, a range that is too large, or a
drawer without a cavity. Review again after the fix.

## Requirements

input/parts.json may also hold requirements, which say what the parts must do: one per moving
part, with an id, the part (its object's name; null when the split did not find it, and reserve is
then the name of the object to create for it), its parent (and parents, when the parent part has
several copies, any of which may carry it), the joint it
needs (revolute, prismatic, or unknown for either moving type), a short text, and a test, such
as min_span, the span in radians that the part list expects of the range. The host checks the GLB you hand off
against them: the joints, the surface against original/original.glb, each hinge and slide swept
through its range for clearance, and MuJoCo, which drives each hinge and slide through its range. Run simulate before finish: it runs the same check on the scene, outside the
time budget, and prints one line per requirement and the top findings (the report is in simulate/).
The requirements cannot be changed. A span target (min_span) is the part list's estimate of the
part's full travel, made from one photo. Set each range to what the part can really do: it must be
clear in the sweep and reachable in MuJoCo, so narrow a range that is blocked. A range that reaches
less than its target still meets the requirement, and is recorded as reduced, while it keeps a
fifth of the target and 10 degrees. Do not widen a range to reach a target through other parts.

## Hand-off

Call finish with a review receipt, a verdict, one short reason and at most three short limitations.
That is the final action. Verdicts:

- articulated: every part that can move has a joint, and review_articulation showed it moving
  correctly, without penetration. Use the receipt of that review (a...). finish refuses articulated for
  a GLB without joints or without an articulation review.
- unchanged: no part can move, or the split is unusable. The split object is delivered without joints.
- needs_review: some joints are missing or wrong, or a part of the list is still missing. Name the
  open defect.

When no joint moves (unchanged, or needs_review without a moving joint),
review_articulation has nothing to render: run review and finish with its receipt (r...).

Do not mark unresolved work as articulated. If the session ends without finish, the controller
delivers your newest checkpoint, or else your newest export, as needs_review.
