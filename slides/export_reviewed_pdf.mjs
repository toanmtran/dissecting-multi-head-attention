// Offline PDF of the reviewed, editable native slide snapshot.
import fs from "node:fs/promises";
import path from "node:path";
import {spawnSync} from "node:child_process";
import {fileURLToPath,pathToFileURL} from "node:url";

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const runtime=await import(pathToFileURL(path.resolve(process.argv[2])).href);
for(const [weight,file] of [[400,"SourceSans3-Regular.ttf"],[600,"SourceSans3-Semibold.ttf"],[700,"SourceSans3-Bold.ttf"]]){
  const source=new Uint8Array(await fs.readFile(path.join(root,"src","fonts",file)));
  // The chart renderer may request its default family for an unstyled tick.
  for(const family of ["Source Sans 3","Arial"]){
    runtime.registerPdfFontFace({family,style:"normal",weight,source});
  }
}
const snapshot=JSON.parse(await fs.readFile(path.join(root,"slides/deck_snapshot.json"),"utf8"));
// Keep the native vector chart, fills, rules and geometry. The print exporter
// sets each complete text line once so word spacing uses the embedded typeface.
for(const slide of snapshot.slides){
  for(const e of slide.elements){
    if(e.shape && e.paragraphs?.length)e.paragraphs=[];
    for(const row of e.table?.rows??[]){
      for(const cell of row.cells){
        cell.text="";
        cell.paragraphs=[];
        for(const element of cell.elements??[])element.paragraphs=[];
      }
    }
  }
}
const deck=runtime.Presentation.load(snapshot);
const pdf=await deck.export({format:"pdf"});
const print=spawnSync(process.env.PYTHON||"python",[path.join(root,"src/slide_pdf.py")],
  {cwd:root,input:Buffer.from(await pdf.arrayBuffer()),stdio:["pipe","pipe","inherit"]});
if(print.error)throw print.error;
if(print.status!==0)throw Error("The native slide PDF export failed");
process.stdout.write(print.stdout);
