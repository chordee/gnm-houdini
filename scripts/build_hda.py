"""Build the GNM Head HDA. Run with hython.

Usage:
  hython scripts/build_hda.py <output_hda_path>
"""

import sys

import hou
import gnm_hda

PY_SOP_CODE = """import gnm_hda
node = hou.pwd()
gnm_hda.build_geometry(node.geometry(), node.parent())
"""

ORDER_HELP = (
    "Lower-numbered components make larger, more global changes;"
    " higher-numbered ones are subtler. Typical useful range is -3 to 3."
)

GENDER_ITEMS = ("female", "male")
ETHNICITY_ITEMS = ("middle_eastern", "asian", "white", "black")
EXPRESSION_LABEL_ITEMS = (
    "surprise", "disgust", "suck", "compress_face", "stretch_face", "happy",
    "squint", "platysma", "blow", "funneler", "smile_wide", "corners_down",
    "pucker", "wink_left", "wink_right", "mouth_left", "mouth_right",
    "lips_roll_in", "snarl", "tongue_center",
)

SAMPLE_IDENTITY_CALLBACK = """
node = kwargs["node"]
import json
import requests
import hou

url = node.parm("server_url").eval().rstrip("/")
try:
    resp = requests.post(
        f"{url}/sample_identity",
        json={
            "gender": node.parm("semantic_gender").eval(),
            "ethnicity": node.parm("semantic_ethnicity").eval(),
            "seed": int(node.parm("semantic_seed").eval()),
        },
        timeout=10,
    )
    resp.raise_for_status()
    identity = resp.json()["identity"]
except Exception as e:
    hou.ui.displayMessage(str(e), severity=hou.severityType.Error, title="GNM Semantic Sampler")
else:
    node.parm("semantic_identity_json").set(json.dumps(identity))
    node.cook(force=True)
"""

SAMPLE_EXPRESSION_CALLBACK = """
node = kwargs["node"]
import json
import requests
import hou

url = node.parm("server_url").eval().rstrip("/")
try:
    resp = requests.post(
        f"{url}/sample_expression",
        json={
            "label": node.parm("semantic_expression_label").eval(),
            "seed": int(node.parm("semantic_expression_seed").eval()),
        },
        timeout=10,
    )
    resp.raise_for_status()
    expression = resp.json()["expression"]
except Exception as e:
    hou.ui.displayMessage(str(e), severity=hou.severityType.Error, title="GNM Semantic Sampler")
else:
    node.parm("semantic_expression_json").set(json.dumps(expression))
    node.cook(force=True)
"""


def _hidden_string(name):
    return hou.StringParmTemplate(name, name, 1, default_value=("",), is_hidden=True)


def _slider(name, label):
    return hou.FloatParmTemplate(
        name, label, 1,
        default_value=(0.0,),
        min=-3.0, max=3.0, min_is_strict=False, max_is_strict=False,
        help=ORDER_HELP,
    )


def _multiparm_block(base, label, size):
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
    value = _slider(base + "_val#", "Component #")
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


def _sizes(names):
    return {prefix: sl.stop - sl.start
            for prefix, sl in gnm_hda.group_slices(names).items()}


def parameter_templates(model):
    id_sizes = _sizes(model.identity_names)
    exp_sizes = _sizes(model.expression_names)

    server_url = hou.StringParmTemplate(
        "server_url", "Semantic Server URL", 1,
        default_value=("http://localhost:8000",))

    identity = hou.FolderParmTemplate("identity_folder", "Identity")
    identity.addParmTemplate(
        hou.IntParmTemplate("seed", "Seed", 1, default_value=(0,)))
    identity.addParmTemplate(
        hou.FloatParmTemplate("strength", "Strength", 1, default_value=(1.0,)))
    identity.addParmTemplate(
        _multiparm_block("head", "Head", id_sizes["head"]))
    for i in range(id_sizes["eyes"]):
        identity.addParmTemplate(_slider(f"eyes_val{i}", f"Eyeball {i}"))
    identity.addParmTemplate(
        _multiparm_block("teeth", "Teeth", id_sizes["teeth"]))
    identity.addParmTemplate(
        hou.MenuParmTemplate("semantic_gender", "Gender",
                              menu_items=GENDER_ITEMS,
                              menu_labels=("Female", "Male")))
    identity.addParmTemplate(
        hou.MenuParmTemplate("semantic_ethnicity", "Ethnicity",
                              menu_items=ETHNICITY_ITEMS,
                              menu_labels=("Middle Eastern", "Asian", "White", "Black")))
    identity.addParmTemplate(
        hou.IntParmTemplate("semantic_seed", "Semantic Seed", 1, default_value=(0,)))
    identity.addParmTemplate(
        hou.FloatParmTemplate("semantic_strength", "Semantic Strength", 1,
                              default_value=(0.0,)))
    identity.addParmTemplate(
        hou.ButtonParmTemplate("sample_identity", "Sample Identity",
                                script_callback=SAMPLE_IDENTITY_CALLBACK,
                                script_callback_language=hou.scriptLanguage.Python))
    identity.addParmTemplate(_hidden_string("semantic_identity_json"))

    expression = hou.FolderParmTemplate("expression_folder", "Expression")
    expression.addParmTemplate(
        hou.IntParmTemplate("exp_seed", "Exp Seed", 1, default_value=(0,)))
    expression.addParmTemplate(
        hou.FloatParmTemplate("exp_strength", "Exp Strength", 1,
                              default_value=(0.0,)))
    for prefix, base, label in (
        ("left_eye_region", "lefteye", "Left Eye"),
        ("right_eye_region", "righteye", "Right Eye"),
        ("lower_face_region", "lowerface", "Lower Face"),
        ("tongue", "tongue", "Tongue"),
    ):
        expression.addParmTemplate(
            _multiparm_block(base, label, exp_sizes[prefix]))
    if exp_sizes["pupils"] != 1:
        raise RuntimeError(
            f"Expected exactly 1 pupils component, found {exp_sizes['pupils']}."
            " The fixed iris_val slider assumes a single component; update"
            " parameter_templates for this model version."
        )
    expression.addParmTemplate(_slider("iris_val", "Iris"))
    expression.addParmTemplate(
        hou.MenuParmTemplate("semantic_expression_label", "Expression Label",
                              menu_items=EXPRESSION_LABEL_ITEMS,
                              menu_labels=tuple(
                                  n.replace("_", " ").title()
                                  for n in EXPRESSION_LABEL_ITEMS)))
    expression.addParmTemplate(
        hou.IntParmTemplate("semantic_expression_seed", "Semantic Seed", 1,
                            default_value=(0,)))
    expression.addParmTemplate(
        hou.FloatParmTemplate("semantic_expression_strength", "Semantic Strength", 1,
                              default_value=(0.0,)))
    expression.addParmTemplate(
        hou.ButtonParmTemplate("sample_expression", "Sample Expression",
                                script_callback=SAMPLE_EXPRESSION_CALLBACK,
                                script_callback_language=hou.scriptLanguage.Python))
    expression.addParmTemplate(_hidden_string("semantic_expression_json"))

    pose = hou.FolderParmTemplate("pose_folder", "Pose")
    for joint, parm in gnm_hda.JOINT_PARMS.items():
        label = joint.replace("_", " ").title() + " Rotation"
        pose.addParmTemplate(_vec3(parm, label, -180.0, 180.0))
    pose.addParmTemplate(_vec3("translation", "Translation", -1.0, 1.0))

    return (server_url, identity, expression, pose)


def build(otl_path):
    model = gnm_hda.get_model()

    container = hou.node("/obj").createNode("geo", "gnm_build")
    subnet = container.createNode("subnet", "gnm_head")

    pysop = subnet.createNode("python", "gnm_generate")
    pysop.parm("python").set(PY_SOP_CODE)

    output = subnet.node("output0") or subnet.createNode("output", "output0")
    output.setInput(0, pysop)
    pysop.setDisplayFlag(True)
    pysop.setRenderFlag(True)

    asset = subnet.createDigitalAsset(
        name="gnm::gnm_head::1.0",
        hda_file_name=otl_path,
        description="GNM Head",
        min_num_inputs=0,
        max_num_inputs=0,
    )

    defn = asset.type().definition()
    ptg = defn.parmTemplateGroup()
    for template in parameter_templates(model):
        ptg.append(template)
    defn.setParmTemplateGroup(ptg)
    defn.save(otl_path)
    print("built HDA:", otl_path)


if __name__ == "__main__":
    build(sys.argv[1])
