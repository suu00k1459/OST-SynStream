import re
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

src=Path('docs/SynStream report - Faisal sections filled.txt').read_text(encoding='utf-8')
# Decode isolated mojibake sequences while leaving already-correct Unicode intact.
for char in ['\u2019','\u2013','\u2014','\u00a0','\u201c','\u201d']:
    broken=char.encode('utf-8').decode('cp1252',errors='replace')
    src=src.replace(broken,char)
d=Document()
s=d.sections[0]
s.page_width=Cm(21); s.page_height=Cm(29.7)
s.left_margin=Cm(2.35); s.right_margin=Cm(2.35)
s.top_margin=Cm(2.12); s.bottom_margin=Cm(2)
s.header_distance=Cm(.9); s.footer_distance=Cm(.9)
def style(name,size,after,before=0,bold=False):
    st=d.styles[name]
    st.font.name='Aptos'; st.font.size=Pt(size); st.font.bold=bold
    st.font.color.rgb=RGBColor(0,0,0)
    f=st.paragraph_format
    f.space_after=Pt(after); f.space_before=Pt(before); f.line_spacing=1.13
    return st
style('Normal',11,7)
style('Title',30,8,bold=True)
style('Subtitle',12,12)
style('Heading 1',17,7,15,True)
style('Heading 2',13,5,11,True)
style('Header',9,0)
style('Footer',9,0)
for name in ['Title','Subtitle','Heading 1','Heading 2']:
    st=d.styles[name]
    st.paragraph_format.keep_with_next=True
    props=st.element.get_or_add_pPr()
    for b in list(props.findall(qn('w:pBdr'))):props.remove(b)
d.styles['Normal'].paragraph_format.widow_control=True
s.header.paragraphs[0].text='TEAM EASTWEST  /  STREAM MINING AND OPEN SOURCE TECHNOLOGY'
f=s.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
f.add_run('SynStream   /   ')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
d.add_paragraph('SynStream Project Report','Title')
d.add_paragraph('Synthetic Time Series Analytics and Real Time Monitoring','Subtitle')
lines=src.splitlines()
p=d.add_paragraph(lines[2].removeprefix('Authors: ').strip())
p.paragraph_format.keep_with_next=True
p=d.add_paragraph('Team EastWest (EW) | MSc in Data Science\nSupervisor Ahmed Fouad Lagha')
p.paragraph_format.keep_with_next=True
def link(p,label,url):
    el=OxmlElement('w:hyperlink')
    el.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    run=OxmlElement('w:r')
    props=OxmlElement('w:rPr')
    st=OxmlElement('w:rStyle');st.set(qn('w:val'),'Hyperlink');props.append(st)
    run.append(props)
    t=OxmlElement('w:t');t.text=label;run.append(t);el.append(run);p._p.append(el)
link(d.add_paragraph(),'SynStream GitHub repository','https://github.com/suu00k1459/OST-SynStream')
d.add_heading('Abstract',1)
heading_starts={
 'SynStream, developed':'Introduction',
 'UCI is a dataset':'Data Sets',
 '[TODO: overview figure':'System Architecture',
 'For deployment':'Docker Deployment',
 'All streaming results':'Storage and Visualization',
 'Replay and windowing verification':'Testing and Experiments',
 'Ingestion and windowing limitations':'Limitations',
 '[1] Steinarsson':'References',
}
def inline(p,line):
    matches=list(re.finditer(r'\[([^\]]+)\]\((https?://[^\s)]+)\)|https?://[^\s)]+',line))
    pos=0
    for m in matches:
        p.add_run(line[pos:m.start()])
        url=m[2] if m[2] else m[0]
        link(p,m[1] or url,url)
        pos=m.end()
    p.add_run(line[pos:])
for raw in lines[9:]:
    line=raw.strip()
    if not line: continue
    for prefix,h in heading_starts.items():
        if line.startswith(prefix):d.add_heading(h,1);break
    if line in ('TimeVAE','TimeGAN'):
        d.add_heading(line,2)
    elif line.startswith('Replay and stream preparation'):
        d.add_heading('Replay and Stream Preparation',2)
        d.add_paragraph('Inayat Muhammad Faisal | Pipelines 1 and 2').runs[0].italic=True
    elif line.startswith('Replay and windowing verification'):
        d.add_heading('Replay and Windowing Verification',2)
        d.add_paragraph('Inayat Muhammad Faisal').runs[0].italic=True
    elif line.startswith('Ingestion and windowing limitations'):
        d.add_heading('Ingestion and Windowing',2)
        d.add_paragraph('Inayat Muhammad Faisal').runs[0].italic=True
        d.add_paragraph(line.split('). ',1)[1])
    else:
        p=d.add_paragraph()
        if re.match(r'^(Background|Goal|Method|Results|Impact|Keywords): ',line):
            label,rest=line.split(': ',1);p.add_run(label+': ').bold=True;p.add_run(rest)
        elif line.startswith('[TODO'):
            run=p.add_run(line);run.italic=True;run.font.color.rgb=RGBColor.from_string('775215')
        else:
            inline(p,line)
            if re.match(r'^\[\d+\]',line):
                p.paragraph_format.left_indent=Cm(.55);p.paragraph_format.first_line_indent=Cm(-.55)
d.core_properties.title='SynStream Project Report'
d.core_properties.author='Team EastWest'
d.save('docs/SynStream Project Report.docx')
