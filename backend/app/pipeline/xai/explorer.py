"""Offline plots built from report-authorized numerical contributions."""

from html import escape


def scatter(examples, ranked, scale):
    """Show a bounded static projection in print and when scripts are off."""
    left, right = ranked[:2]
    xs = [r.contributions[left] for r in examples]
    ys = [r.contributions[right] for r in examples]
    xmax = max(map(abs, xs))
    ymax = max(map(abs, ys))
    marks = []
    for n, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
        px = 280 + 224 * (x / (xmax or 1))
        py = 140 - 106 * (y / (ymax or 1))
        marks.append(
            f'<circle cx="{px}" cy="{py}" r="4" fill="#00677c"/><text x="{px + 6}" y="{py}" fill="#173656">{n}</text>'
        )
    return (
        '<figure><svg viewBox="0 0 560 280" role="img" aria-label="Signed effects of two factors by case" style="display:block;width:100%;max-width:640px">'
        '<path d="M56 140H504 M280 34V246" stroke="#62748b"/>'
        f'<text x="510" y="151">+X</text><text x="265" y="22">+Y</text>{"".join(marks)}</svg>'
        f"<figcaption>X = {escape(left)} (±{xmax:.4g}), Y = {escape(right)} (±{ymax:.4g}) in {escape(scale)} units. "
        "Both axes cross at zero. Right and up mean larger signed contributions. Numbers match cases in the table. Points may overlap.</figcaption></figure>"
    )


def explorer(a):
    """Provide print evidence even if browser scripting is unavailable."""
    if not a.outputs or a.options.report_level == "summary":
        return "", ""
    printed = []
    dynamic = []
    for out in a.outputs[: a.options.plot_outputs]:
        ranked = sorted(out.importance, key=out.importance.get, reverse=True)[:12]
        peak = max(out.importance.values())
        title = escape(str(out.label))
        scope = (
            "Selected cases only"
            if a.sampling and a.sampling.scope == "targeted"
            else "Analyzed sample"
        )
        rows = "".join(
            f'<tr><th scope="row">{escape(k)}</th><td><meter min="0" max="1" value="{out.importance[k] / peak if peak else 0}"></meter> {out.importance[k]:.6g}</td></tr>'
            for k in ranked
        )
        printed.append(
            f"<h3>{title} · {scope}</h3><p>Longer bars indicate larger average effects in either direction. Each chart scales to its own largest value.</p><table><caption>Mean absolute contribution in {escape(a.scale)} units</caption><tbody>{rows}</tbody></table>"
        )
        if a.options.individual_examples != "include":
            continue
        examples = out.examples[: a.options.report_examples]
        if len(examples) < 3 or len(ranked) < 2:
            printed.append(
                "<p>Plotting individual cases requires at least three displayed examples and two inputs.</p>"
            )
            continue
        columns = "".join(f'<th scope="col">{escape(n)}</th>' for n in ranked)
        points = "".join(
            f'<tr><th scope="row">{i}</th><td>{r.output}</td>'
            + "".join(f"<td>{r.contributions[n]}</td>" for n in ranked)
            + "</tr>"
            for i, r in enumerate(examples, 1)
        )
        table = f'<div style="overflow:auto"><table><caption>Displayed examples in report order. Signed contributions are in {escape(a.scale)} units.</caption><thead><tr><th>Case</th><th>Model output</th>{columns}</tr></thead><tbody>{points}</tbody></table></div>'
        printed.append(
            "<p>Read across each case to compare signed contributions. The output also includes the baseline and any unlisted inputs.</p>"
        )
        static_rows = "".join(
            f"<tr><td>{i}</td><td>{r.output:.6g}</td><td>{r.contributions[ranked[0]]:.6g}</td><td>{r.contributions[ranked[1]]:.6g}</td></tr>"
            for i, r in enumerate(examples, 1)
        )
        compact = f"<table><caption>First two inputs by contribution magnitude</caption><thead><tr><th>Case</th><th>Output</th><th>{escape(ranked[0])}</th><th>{escape(ranked[1])}</th></tr></thead><tbody>{static_rows}</tbody></table>"
        dynamic.append(
            (len(printed), table, scatter(examples, ranked, a.scale) + compact)
        )
    if not dynamic:
        return "".join(printed), "".join(printed)
    static = printed.copy()
    for index, table, compact in reversed(dynamic):
        static.insert(index, compact)
        printed.insert(
            index,
            '<div class="impact-map">'
            + CONTROLS
            + table
            + '</div><div class="paper-only">'
            + compact
            + "</div>",
        )
    return (
        "<style>.paper-only{display:none}@media print{.paper-only{display:block}.impact-map{display:none}}</style>"
        + "".join(printed)
        + SCRIPT,
        "".join(static),
    )


CONTROLS = """
<div class="interactive-only" hidden>
<p>Compare two inputs across displayed cases. Each dot shows their signed effects. Switch to 3D to add the model output. These examples cannot establish interactions or cause.</p>
<label>X contribution <select></select></label>
<label>Y contribution <select></select></label>
<label><input type="checkbox">3D</label>
<label>Rotate <input type="range" min="-180" max="180" value="30"></label>
<label>Zoom <input type="range" min="60" max="160" value="100"></label>
<button type="button">Reset</button>
<svg viewBox="0 0 640 410" role="img" aria-label="Contributions by case, with data table below" style="width:100%;max-width:720px;display:block"></svg>
<p aria-live="polite"></p>
</div>
"""

SCRIPT = """
<script>
for (const box of document.querySelectorAll('.impact-map')){
 const panel=box.firstElementChild, table=box.querySelector('table');
 const [x,y]=panel.querySelectorAll('select'),[depth,angle,zoom]=panel.querySelectorAll('input');
 const svg=panel.querySelector('svg'), note=panel.querySelector('[aria-live]');
 const labels=Array.from(table.rows[0].cells,c=>c.textContent);
 const data=Array.from(table.tBodies[0].rows,r=>Array.from(r.cells,c=>Number(c.textContent)));
 for (let j=2;j<labels.length;j++) for(const list of [x,y]) list.add(new Option(labels[j],j));
 function draw(){
   svg.replaceChildren();
   const dim=depth.checked,cols=[+x.value,+y.value,1];
   angle.disabled=!dim;
   if(cols[0]===cols[1]){note.textContent='Choose two different inputs.';return;}
   const max=cols.map(j=>Math.max(...data.map(row=>Math.abs(row[j]))));
   const a=dim?angle.value*Math.PI/180:0, c=Math.cos(a),s=Math.sin(a), scale=zoom.value*1.15;
   function project([u,v,w]){
     return [320+scale*(c*u-s*w),205-scale*(dim?0.72*v+0.34*(s*u+c*w):v)];
   }
   function put(tag,attrs,text,parent=svg){
     const n=document.createElementNS(svg.namespaceURI,tag);
     for (const [key,value] of Object.entries(attrs)) n.setAttribute(key,value);
     if(text!==undefined)n.textContent=text;
     parent.append(n);return n;
   }
   const caption=cols.slice(0,dim?3:2).map((col,j)=>{
     const vec=[0,0,0];vec[j]=1;
     const [x2,y2]=project(vec),[x1,y1]=project(vec.map(n=>-n));
     put('line',{x1,y1,x2,y2,stroke:'#64748b'});
     put('text',{x:x2,y:y2-6,fill:'#173656'},'+'+'XYZ'[j]);
     return 'XYZ'[j]+' = '+labels[col]+' (±'+max[j].toPrecision(4)+')';
   }).join(' · ');
   note.textContent=caption+'. Axes are scaled separately. The centre is zero. Overlapping dots may hide cases.';
   for (const row of data){
     const [cx,cy]=project(cols.map((j,i)=>max[i]?row[j]/max[i]:0));
     const text='Case '+row[0]+' · '+cols.slice(0,dim?3:2).map(j=>labels[j]+' '+row[j]).join(' · ');
     const dot=put('circle',{cx,cy,r:6,fill:'#00677c',stroke:'white',tabindex:0,'aria-label':text});
     put('title',{},text,dot);
     dot.onfocus=dot.onmouseenter=()=>note.textContent=text;
     dot.onblur=dot.onmouseleave=()=>note.textContent=caption;
     put('text',{x:cx+8,y:cy,fill:'#173656'},String(row[0]));
   }
 }
 function reset(){x.selectedIndex=0;y.selectedIndex=1;angle.value=30;zoom.value=100;depth.checked=false;draw();}
 panel.oninput=draw;panel.querySelector('button').onclick=reset;
 reset();panel.hidden=false;
}
</script>"""
