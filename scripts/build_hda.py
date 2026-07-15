"""Build the GNM Head HDA. Run with hython.

Usage:
  hython scripts/build_hda.py <output_hda_path>
"""

import sys

import hou

PY_SOP_CODE = """import gnm_hda
node = hou.pwd()
gnm_hda.build_geometry(node.geometry(), node.parent().evalParm("seed"), node.parent().evalParm("strength"))
"""


def build(otl_path):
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
    ptg.append(hou.IntParmTemplate("seed", "Seed", 1, default_value=(0,)))
    ptg.append(hou.FloatParmTemplate("strength", "Strength", 1, default_value=(1.0,)))
    defn.setParmTemplateGroup(ptg)
    defn.save(otl_path)
    print("built HDA:", otl_path)


if __name__ == "__main__":
    build(sys.argv[1])
