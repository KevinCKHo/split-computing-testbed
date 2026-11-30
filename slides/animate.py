"""Add click animations to the 'twist' slide of the deck built by build.js.

pptxgenjs cannot write animations, so this inserts a <p:timing> tree:
click 1: image packet appears and flies to the server (fast);
click 2: activation packet appears and crawls to the server (slow);
click 3: punchline fades in.
Usage: python animate.py deck.pptx
"""
import re, sys, zipfile, shutil, tempfile, os

SLIDE_W_IN = 13.333

def main(path):
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
        names = z.namelist()
    sdir = os.path.join(tmp, "ppt", "slides")
    target = None
    for f in sorted(os.listdir(sdir)):
        if f.endswith(".xml"):
            x = open(os.path.join(sdir, f), encoding="utf-8").read()
            if 'name="packet image"' in x:
                target, xml = f, x
                break
    if not target:
        sys.exit("twist slide not found")
    def spid(name):
        m = re.search(r'<p:cNvPr id="(\d+)" name="%s"' % re.escape(name), xml)
        if not m:
            sys.exit("shape not found: " + name)
        return m.group(1)
    img, act, pun = spid("packet image"), spid("packet activation"), spid("twist punchline")
    n = [2]
    def nid():
        n[0] += 1
        return str(n[0])
    def appear(sp, node):
        return (f'<p:par><p:cTn id="{nid()}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" nodeType="{node}">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{nid()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{nid()}" dur="400"/>'
                f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl></p:cBhvr></p:animEffect></p:childTnLst></p:cTn></p:par>')
    def move(sp, dx_in, dur):
        dx = dx_in / SLIDE_W_IN
        return (f'<p:par><p:cTn id="{nid()}" presetID="0" presetClass="path" presetSubtype="0" accel="30000" decel="30000" fill="hold" nodeType="afterEffect">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:animMotion origin="layout" path="M 0 0 L {dx:.5f} 0 E" pathEditMode="relative" ptsTypes="AA">'
                f'<p:cBhvr><p:cTn id="{nid()}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl>'
                f'<p:attrNameLst><p:attrName>ppt_x</p:attrName><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr>'
                f'</p:animMotion></p:childTnLst></p:cTn></p:par>')
    def step(delay, inner):
        return (f'<p:par><p:cTn id="{nid()}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/></p:stCondLst>'
                f'<p:childTnLst>{inner}</p:childTnLst></p:cTn></p:par>')
    def click(*steps):
        return (f'<p:par><p:cTn id="{nid()}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
                f'<p:childTnLst>{"".join(steps)}</p:childTnLst></p:cTn></p:par>')
    # lane runs from x=3.8 to 9.6 in
    c1 = click(step(0, appear(img, "clickEffect")), step(400, move(img, 9.6 - 3.8 - 0.95, 700)))
    c2 = click(step(0, appear(act, "clickEffect")), step(400, move(act, 9.6 - 3.8 - 3.0, 5000)))
    c3 = click(step(0, appear(pun, "clickEffect")))
    timing = ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
              '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
              + c1 + c2 + c3 +
              '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
              '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
              '</p:childTnLst></p:cTn></p:par></p:tnLst>'
              f'<p:bldLst><p:bldP spid="{img}" grpId="0" animBg="1"/><p:bldP spid="{act}" grpId="0" animBg="1"/><p:bldP spid="{pun}" grpId="0" animBg="1"/></p:bldLst>'
              '</p:timing>')
    assert "<p:timing" not in xml
    if "<p:extLst>" in xml.split("</p:clrMapOvr>")[-1]:
        xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + timing, 1)
    else:
        xml = xml.replace("</p:sld>", timing + "</p:sld>")
    open(os.path.join(sdir, target), "w", encoding="utf-8").write(xml)
    out = path + ".tmp"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:  # keep original order ([Content_Types].xml first)
            z.write(os.path.join(tmp, name), name)
    shutil.move(out, path)
    shutil.rmtree(tmp)
    print("animated", target)

if __name__ == "__main__":
    main(sys.argv[1])
