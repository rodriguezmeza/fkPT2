#!/usr/bin/env python3
"""Render the four editable fkPT2 review reports with ReportLab.

Requires reportlab and local Markdown sources under docs/reports (kept
out of public source and package resources). Numerical measurements are generated separately; rendering
never runs the solver or resumes a chain. Visual QA uses Poppler after this.
"""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, LongTable, TableStyle, Image, Preformatted, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
DATE = '2026-12-01'
REPORTS = ('scientific', 'numerical', 'programming', 'technical')


def fonts():
    import reportlab
    base = Path(reportlab.__file__).parent/'fonts'
    for name, filename in [('Review','Vera.ttf'),('Review-Bold','VeraBd.ttf'),('Review-Italic','VeraIt.ttf'),('Review-BoldItalic','VeraBI.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(base/filename)))
    pdfmetrics.registerFontFamily('Review',normal='Review',bold='Review-Bold',italic='Review-Italic',boldItalic='Review-BoldItalic')


def inline(text):
    text = text.replace('\u2011','-').replace('\u2013','-').replace('\u2014',' - ')
    text = escape(text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier" size="8.7">\1</font>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'https?://[^\s<>]+',lambda m: f'<link href="{m[0]}" color="#245f89">{m[0]}</link>',text)
    return text


def render(source, destination):
    navy=colors.HexColor('#17354d');teal=colors.HexColor('#0d7478');muted=colors.HexColor('#526675')
    styles=getSampleStyleSheet()
    body=ParagraphStyle('Body',fontName='Review',fontSize=9.6,leading=14.4,spaceAfter=7.5,textColor=navy,splitLongWords=True)
    title=ParagraphStyle('Title',parent=body,fontName='Review-Bold',fontSize=25,leading=30,spaceBefore=8,spaceAfter=16)
    h2=ParagraphStyle('Section',parent=body,fontName='Review-Bold',fontSize=13.3,leading=18,spaceBefore=14,spaceAfter=7,keepWithNext=True,textColor=teal)
    h3=ParagraphStyle('Subsection',parent=h2,fontSize=11,leading=15)
    bullet=ParagraphStyle('Bullet',parent=body,leftIndent=12,firstLineIndent=0,bulletIndent=0,spaceAfter=5)
    small=ParagraphStyle('Small',parent=body,fontSize=8.1,leading=11.2,spaceAfter=0)
    head=ParagraphStyle('TableHead',parent=small,fontName='Review-Bold',textColor=colors.white)
    code=ParagraphStyle('Code',parent=body,fontName='Courier',fontSize=8,leading=11,backColor=colors.HexColor('#eef4f7'),leftIndent=8,rightIndent=8,spaceBefore=4,spaceAfter=8)
    story=[]; lines=source.read_text().splitlines();i=0; report_title=''
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith('# '):
            report_title=line[2:];story.append(Paragraph(inline(report_title),title));story.append(Paragraph('SOURCE REVIEW  /  1 DECEMBER 2026',ParagraphStyle('Kicker',parent=small,textColor=muted,spaceAfter=13)));i+=1;continue
        if line.startswith('## '):story.append(Paragraph(inline(line[3:]),h2));i+=1;continue
        if line.startswith('### '):story.append(Paragraph(inline(line[4:]),h3));i+=1;continue
        if line.startswith('```'):
            content=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):content.append(lines[i]);i+=1
            story.append(Preformatted('\n'.join(content),code,maxLineLength=100));i+=1;continue
        match=re.match(r'!\[([^]]*)\]\(([^)]+)\)',line)
        if match:
            image=Image(str(source.parent/match[2]));ratio=min(6.6*inch/image.imageWidth,3.5*inch/image.imageHeight);image.drawWidth=image.imageWidth*ratio;image.drawHeight=image.imageHeight*ratio;story.extend([Spacer(1,8),image,Paragraph(inline(match[1]),small),Spacer(1,8)]);i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',x.replace(' ','')) for x in row):rows.append(row)
                i+=1
            count=len(rows[0]);width=6.6*inch
            if count==2:widths=[width*.39,width*.61]
            elif count==6:widths=[width*.26]+[width*.148]*5
            elif count==5:widths=[width*.2]*5
            else:widths=[width/count]*count
            cells=[[Paragraph(inline(cell),head if r==0 else small) for cell in row] for r,row in enumerate(rows)]
            table=LongTable(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f7'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#cad6df'))]));story.append(KeepTogether([table,Spacer(1,9)]));continue
        if line.startswith('- '):story.append(Paragraph(inline(line[2:]),bullet,bulletText='\u2022'));i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','- ','```','![')):
            paragraph.append(lines[i].strip());i+=1
        story.append(Paragraph(inline(' '.join(paragraph)),body))
    def page(canvas,doc):
        canvas.saveState();w,h=doc.pagesize
        canvas.setStrokeColor(colors.HexColor('#c8d5df'));canvas.line(.8*inch,h-.58*inch,w-.8*inch,h-.58*inch)
        canvas.setFont('Review',7.5);canvas.setFillColor(muted);canvas.drawString(.8*inch,h-.43*inch,'fkPT2  |  Scientific software review');canvas.drawRightString(w-.8*inch,h-.43*inch,DATE)
        canvas.line(.8*inch,.54*inch,w-.8*inch,.54*inch);canvas.drawString(.8*inch,.36*inch,'Development source audit - scope and limitations stated in report');canvas.drawRightString(w-.8*inch,.36*inch,str(doc.page));canvas.restoreState()
    destination.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(destination),pagesize=(8.27*inch,11.69*inch),rightMargin=.8*inch,leftMargin=.8*inch,topMargin=.8*inch,bottomMargin=.8*inch,title=report_title,author='fkPT2 source review',subject='Scientific, numerical, programming and technical analysis')
    doc.build(story,onFirstPage=page,onLaterPages=page)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'output/pdf');args=parser.parse_args();fonts()
    for report in REPORTS:
        path=args.output/f'fkpt2_{report}_review_{DATE}.pdf';render(ROOT/'docs/reports'/f'{report}.md',path);print(path)

if __name__=='__main__':main()
