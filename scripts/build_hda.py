"""Build the GNM Head HDA. Run with hython.

Usage:
  hython scripts/build_hda.py <output_hda_path>
"""

import sys

import hou
import gnm_hda
from gnm.shape import semantic_sampler

PY_SOP_CODE = """import {module}
node = hou.pwd()
for warning in {module}.{function}(node.geometry(), node.parent(){inputs}):
    node.addWarning(warning)
"""

ORDER_HELP = (
    "Lower-numbered components make larger, more global changes;"
    " higher-numbered ones are subtler. Typical useful range is -3 to 3."
)


def _enum_menu(name, label, enum_class):
    # Menus evaluate to the item index, which must equal the enum value.
    items = tuple(member.name.lower() for member in enum_class)
    assert [member.value for member in enum_class] == list(range(len(items)))
    return hou.MenuParmTemplate(
        name, label, menu_items=items,
        menu_labels=tuple(item.replace("_", " ").title() for item in items))


def slider(name, label):
    return hou.FloatParmTemplate(
        name, label, 1,
        default_value=(0.0,),
        min=-3.0, max=3.0, min_is_strict=False, max_is_strict=False,
        help=ORDER_HELP,
    )


def strength_parm(name, label, default=0.0):
    return hou.FloatParmTemplate(
        name, label, 1, default_value=(default,),
        min=0.0, max=2.0, min_is_strict=False, max_is_strict=False,
    )


def multiparm_block(base, label, size):
    folder = hou.FolderParmTemplate(
        base + "_components",
        f"{label} Components (max {size})",
        folder_type=hou.folderType.MultiparmBlock,
        tags={"multistartoffset": "0"},
    )
    enable = hou.ToggleParmTemplate(
        base + "_enable#", "Enable", default_value=True,
        help="Off ignores this component's offset but keeps its value and keys.",
    )
    enable.setJoinWithNext(True)
    value = slider(base + "_val#", "Component #")
    value.setConditional(
        hou.parmCondType.DisableWhen, "{ " + base + "_enable# == 0 }")
    folder.addParmTemplate(enable)
    folder.addParmTemplate(value)
    return folder


def _vec3(name, label, min_val, max_val):
    return hou.FloatParmTemplate(
        name, label, 3, default_value=(0.0, 0.0, 0.0),
        naming_scheme=hou.parmNamingScheme.XYZW,
        min=min_val, max=max_val, min_is_strict=False, max_is_strict=False,
    )


def _face_shape_label(name):
    words = name.split("_")
    if len(words[-1]) <= 2:  # l, r, t, b, or a corner such as lt
        return " ".join(words[:-1]).title() + " " + words[-1].upper()
    return " ".join(words).title()


def _face_shapes_folder():
    tab = hou.FolderParmTemplate("face_shapes_folder", "Face Shapes")
    for group, names in gnm_hda.FACE_SHAPES.items():
        folder = hou.FolderParmTemplate(
            "shapes_" + group.lower().replace(" ", "_"), group,
            folder_type=hou.folderType.Collapsible)
        for name in names:
            folder.addParmTemplate(hou.FloatParmTemplate(
                "shape_" + name, _face_shape_label(name), 1, default_value=(0.0,),
                min=0.0, max=1.0, min_is_strict=False, max_is_strict=False))
        tab.addParmTemplate(folder)
    return tab


def _file_folder(base, label, pattern, help_text):
    folder = hou.FolderParmTemplate(
        base + "_folder", label, folder_type=hou.folderType.Collapsible)
    folder.addParmTemplate(hou.StringParmTemplate(
        base, label + " File", 1, string_type=hou.stringParmType.FileReference,
        tags={"filechooser_pattern": pattern}, help=help_text))
    start = hou.FloatParmTemplate(
        base + "_start", "Start Frame", 1, default_value=(1.0,),
        min=1.0, max=240.0, min_is_strict=False, max_is_strict=False,
        help="The frame where the file's first sample plays.")
    start.setConditional(hou.parmCondType.DisableWhen, '{ ' + base + ' == "" }')
    folder.addParmTemplate(start)
    return folder


def _files_folder():
    tab = hou.FolderParmTemplate("files_folder", "Files")
    gnm_file = _file_folder(
        "gnm_file", "GNM", "*.npz",
        "GNM parameters (.npz) that add to the Identity, Expression, and Pose"
        " tabs. See docs/file-formats.md for the format.")
    strength = strength_parm("gnm_file_exp_strength", "Expression Strength", default=1.0)
    strength.setHelp("Scales the file's expression. 1 keeps it as it is.")
    smooth = hou.IntParmTemplate(
        "gnm_file_smooth", "Smooth Frames", 1, default_value=(0,),
        min=0, max=10, min_is_strict=True, max_is_strict=False,
        help="Averages the file's expression and pose over this many frames on each"
             " side, to remove jitter. 0 is off.")
    for template in (strength, smooth):
        template.setConditional(hou.parmCondType.DisableWhen, '{ gnm_file == "" }')
        gnm_file.addParmTemplate(template)
    tab.addParmTemplate(gnm_file)
    tab.addParmTemplate(_file_folder(
        "openxr_file", "OpenXR", "*.json",
        "OpenXR face-tracking weights (.json) that add to the Face Shapes tab."
        " See docs/file-formats.md for the format."))
    return tab


def _callback(function):
    return dict(script_callback=f"import gnm_fit_client; gnm_fit_client.{function}(kwargs['node'])",
                script_callback_language=hou.scriptLanguage.Python)


def _prediction_folder():
    tab = hou.FolderParmTemplate("prediction_folder", "Prediction")
    tab.addParmTemplate(hou.StringParmTemplate(
        "fit_server", "Server", 1, default_value=("http://localhost:8002",),
        help="The GNM Prediction server. See server/README.md."))
    tab.addParmTemplate(hou.StringParmTemplate(
        "fit_plate", "Plate", 1, string_type=hou.stringParmType.FileReference,
        tags={"filechooser_pattern": "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"
                                     " *.mp4 *.mov *.avi *.mkv *.webm"},
        help="A photo, a video, or an image sequence such as frame_$F4.jpg,"
             " undistorted. It may be a scaled copy, such as a proxy, but not cropped."))
    tab.addParmTemplate(hou.StringParmTemplate(
        "fit_camera", "Camera", 1, string_type=hou.stringParmType.NodeReference,
        tags={"opfilter": "!!OBJ/CAMERA!!", "oprelative": "."},
        help="The camera that shot the plate. Leave empty to have one estimated."))
    tab.addParmTemplate(hou.IntParmTemplate(
        "fit_range", "Frame Range", 2, naming_scheme=hou.parmNamingScheme.Base1,
        default_expression=("$FSTART", "$FEND"),
        default_expression_language=(hou.scriptLanguage.Hscript,) * 2,
        help="Plate frame 0 is at the first frame. A photo uses only that frame;"
             " a video or a sequence covers the range."))
    tab.addParmTemplate(hou.StringParmTemplate(
        "fit_output", "Download Folder", 1, default_value=("$HIP/gnm_fit",),
        string_type=hou.stringParmType.FileReference, file_type=hou.fileType.Directory,
        help="Where fitted results are saved."))
    tab.addParmTemplate(hou.ToggleParmTemplate(
        "fit_accurate", "Accurate Tracking", default_value=False,
        help="For a video, follow the face with the larger landmark model, as GNM's"
             " own example does. Several times slower; use it when the default"
             " tracking loses the face or the fit slips."))
    tab.addParmTemplate(hou.ToggleParmTemplate(
        "fit_force", "Fit Again", default_value=False,
        help="Fit even when the server has a result for the same request."))
    tab.addParmTemplate(hou.ButtonParmTemplate(
        "fit_run", "Fit", join_with_next=True, **_callback("fit"),
        help="Send the plate and camera to the server. The result fills in GNM File."))
    tab.addParmTemplate(hou.ButtonParmTemplate("fit_cancel", "Cancel", **_callback("cancel")))
    tab.addParmTemplate(hou.StringParmTemplate("fit_status", "Status", 1))
    tab.addParmTemplate(hou.StringParmTemplate("fit_job", "Job", 1, is_hidden=True))
    tab.addParmTemplate(hou.StringParmTemplate(
        "fit_estimated_camera", "Estimated Camera", 1, is_hidden=True,
        string_type=hou.stringParmType.NodeReference))
    return tab


def _sizes(names):
    return {prefix: sl.stop - sl.start
            for prefix, sl in gnm_hda.group_slices(names).items()}


def expression_folder(model):
    exp_sizes = _sizes(model.expression_names)
    expression = hou.FolderParmTemplate("expression_folder", "Expression")
    expression.addParmTemplate(
        hou.IntParmTemplate("exp_seed", "Exp Seed", 1, default_value=(0,)))
    expression.addParmTemplate(strength_parm("exp_strength", "Exp Strength"))
    for prefix, base in gnm_hda.EXPRESSION_MULTIPARM_GROUPS.items():
        label = prefix.removesuffix("_region").replace("_", " ").title()
        expression.addParmTemplate(
            multiparm_block(base, label, exp_sizes[prefix]))
    if exp_sizes["pupils"] != 1:
        raise RuntimeError(
            f"Expected exactly 1 pupils component, found {exp_sizes['pupils']}."
            " The fixed iris_val slider assumes a single component; update"
            " expression_folder for this model version."
        )
    expression.addParmTemplate(slider("iris_val", "Iris"))
    expression.addParmTemplate(
        _enum_menu("semantic_expression_label", "Expression Label",
                   semantic_sampler.Expression))
    expression.addParmTemplate(
        hou.IntParmTemplate("semantic_expression_seed", "Semantic Seed", 1,
                            default_value=(0,)))
    expression.addParmTemplate(
        strength_parm("semantic_expression_strength", "Semantic Strength"))
    return expression


def parameter_templates(model):
    id_sizes = _sizes(model.identity_names)

    identity = hou.FolderParmTemplate("identity_folder", "Identity")
    identity.addParmTemplate(
        hou.IntParmTemplate("seed", "Seed", 1, default_value=(0,)))
    identity.addParmTemplate(strength_parm("strength", "Strength", default=1.0))
    identity.addParmTemplate(
        multiparm_block("head", "Head", id_sizes["head"]))
    for i in range(id_sizes["eyes"]):
        identity.addParmTemplate(slider(f"eyes_val{i}", f"Eyeball {i}"))
    identity.addParmTemplate(
        multiparm_block("teeth", "Teeth", id_sizes["teeth"]))
    identity.addParmTemplate(
        _enum_menu("semantic_gender", "Gender", semantic_sampler.Gender))
    identity.addParmTemplate(
        _enum_menu("semantic_ethnicity", "Ethnicity", semantic_sampler.Ethnicity))
    identity.addParmTemplate(
        hou.IntParmTemplate("semantic_seed", "Semantic Seed", 1, default_value=(0,)))
    identity.addParmTemplate(strength_parm("semantic_strength", "Semantic Strength"))

    pose = hou.FolderParmTemplate("pose_folder", "Pose")
    for joint, parm in gnm_hda.JOINT_PARMS.items():
        label = joint.replace("_", " ").title() + " Rotation"
        pose.addParmTemplate(_vec3(parm, label, -180.0, 180.0))
    pose.addParmTemplate(_vec3("translation", "Translation", -1.0, 1.0))

    return (identity, expression_folder(model), _face_shapes_folder(), pose, _files_folder(),
            _prediction_folder())


def build_asset(otl_path, name, description, module, templates,
                outputs=(("build_geometry", "Output 1"),), inputs=(), min_inputs=0,
                scripts=None):
    """outputs holds the module function and the label of each node output.

    inputs holds the label of each node input. Every function gets the geometry
    of each input, or None for an input that is not connected. scripts maps an event, such as OnLoaded, to its Python
    code.
    """
    container = hou.node("/obj").createNode("geo", "gnm_build")
    subnet = container.createNode("subnet", name)

    for i, (function, _) in enumerate(outputs):
        pysop = subnet.createNode("python", function if i else "gnm_generate")
        pysop.parm("python").set(PY_SOP_CODE.format(
            module=module, function=function,
            inputs="".join(f", node.inputGeometry({j})" for j in range(len(inputs)))))
        for j in range(len(inputs)):
            pysop.setInput(j, subnet.indirectInputs()[j])
        output = subnet.node(f"output{i}") or subnet.createNode("output", f"output{i}")
        output.parm("outputidx").set(i)
        output.setInput(0, pysop)
    subnet.node("output0").setDisplayFlag(True)
    subnet.node("output0").setRenderFlag(True)

    asset = subnet.createDigitalAsset(
        name=f"gnm::{name}::1.0",
        hda_file_name=otl_path,
        description=description,
        min_num_inputs=min_inputs,
        max_num_inputs=len(inputs),
    )

    defn = asset.type().definition()
    ptg = defn.parmTemplateGroup()
    for template in templates:
        ptg.append(template)
    defn.setParmTemplateGroup(ptg)
    if len(outputs) > 1 or inputs:
        # HOM cannot name inputs and outputs, so replace the default input
        # labels in the dialog script.
        defn.setMaxNumOutputs(len(outputs))
        script = defn.sections()["DialogScript"]
        lines = script.contents().splitlines(keepends=True)
        first = next(i for i, line in enumerate(lines) if "inputlabel" in line)
        lines = [line for line in lines if "inputlabel" not in line]
        lines[first:first] = [
            f'    {kind}label\t{i}\t"{label}"\n'
            for kind, labels in (("input", inputs), ("output", [o[1] for o in outputs]))
            for i, label in enumerate(labels, 1)]
        script.setContents("".join(lines))
    for event, code in (scripts or {}).items():
        defn.addSection(event, code)
        defn.setExtraFileOption(f"{event}/IsPython", True)
    defn.save(otl_path)
    print("built HDA:", otl_path)


if __name__ == "__main__":
    build_asset(sys.argv[1], "gnm_head", "GNM Head", "gnm_hda",
                parameter_templates(gnm_hda.get_model()),
                scripts={"OnLoaded": "import gnm_fit_client\n"
                                     "gnm_fit_client.reset_copied_head(kwargs['node'])\n"})
