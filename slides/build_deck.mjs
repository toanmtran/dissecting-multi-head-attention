// Native two-column slides for the course presentation. All geometry is in slide pixels.
const ink="#203136", muted="#586967", blue="#276585", teal="#347C72", copper="#A45D3C";
const paleBlue="#DCEAF2", paleTeal="#D0E7E1", paleWarm="#EFDECE", rule="#CDD7D4";
const font="Source Sans 3";
const paper="https://papers.nips.cc/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html";
const peer="https://github.com/Stevenlee206/project-58-dissecting-mha/tree/905699ad8b5feb800564ffa05cb1a3f3b9f162db";

function type(slide,name,copy,x,y,w,h,size=27,{color=ink,bold=false,align="left"}={}) {
  const t=slide.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{fill:"none",width:0,style:"solid"}});
  t.text=copy;
  t.text.style={typeface:font,fontSize:size,color,bold,alignment:align,verticalAlignment:"middle",
    wrap:"none",insets:{left:0,right:0,top:0,bottom:0}};
  return t;
}
function block(s,name,x,y,w,h,fill,edge="none",stroke=0,geometry="rect") {
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},fill,
    line:{fill:edge,width:stroke,style:"solid"}});
}
function line(s,x,y,w,h=1,color=rule) {return block(s,"Rule",x,y,w,h,color);}
function text(s,name,copy,x,y,w,h,size=27){return type(s,name,copy,x,y,w,h,size);}
function small(s,copy,x,y,w,color=muted){return type(s,copy,copy,x,y,w,33,23,{color});}
function lead(s,copy,x,y,w,color=ink){return type(s,copy,copy,x,y,w,50,34,{color,bold:true});}
function header(s,title,n) {
  type(s,"Title",title,62,40,1149,70,48,{bold:true});
  line(s,64,132,1152,1.5);
  type(s,"Folio",String(n),1173,665,41,24,18,{color:muted,align:"right"});
}
function unit(s,copy,x,y,w){return type(s,"Axis or measurement",copy,x,y,w,30,20,{color:muted});}
function boxCaption(s,name,copy,x,y,w,h,fill,edge) {
  block(s,name,x,y,w,h,fill,edge,1.25);
  type(s,name+" label",copy,x+4,y,w-8,h,25,{align:"center"});
}
function wires(s,points,color=muted) {
  for(let i=1;i<points.length;i++) {
    const [x,y]=points[i-1], [xx,yy]=points[i];
    if(x===xx) line(s,x-1,Math.min(y,yy),2,Math.abs(yy-y),color);
    else line(s,Math.min(x,xx),y-1,Math.abs(xx-x),2,color);
  }
}
function oldNew(s,phrase,full,pruned,y,color) {
  type(s,"Example",phrase,603,y,575,60,28,{color,bold:true});
  type(s,"Probability before",full,611,y+70,112,54,39);
  type(s,"Change","→",752,y+68,72,54,38,{color:muted});
  type(s,"Probability after",pruned,851,y+70,158,54,39,{color,bold:true});
}
function matrix(s,m,x,y,w) {
  const cells=m.matrix.length, step=w/cells;
  type(s,"Head identifier","Layer "+m.layer+"  ·  Head "+m.head,x,y-48,w+25,40,25,{bold:true});
  for(let i=0;i<cells;i++)for(let j=0;j<cells;j++) {
    const v=m.matrix[i][j];
    const rgb=[244+(32-244)*v,247+(79-247)*v,247+(106-247)*v];
    const fill="#"+rgb.map(k=>Math.round(k).toString(16).padStart(2,"0")).join("");
    block(s,"Row "+(i+1)+", column "+(j+1)+", weight "+v.toFixed(5),x+j*step,y+i*step,step+.15,step+.15,fill);
  }
  block(s,"Query row for but",x,y+7*step,w,step,"none",copper,2);
  const k=x+(m.keyPosition-.5)*step;
  line(s,k-1,y+w,2,11,blue);
  type(s,"Key with largest weight",m.key+"  "+m.weight,k-80,y+w+14,160,38,24,{color:blue,bold:true,align:"center"});
}
function plotAccuracy(s,d) {
  s.charts.add("scatter",{position:{left:550,top:186,width:644,height:405},scatterOptions:{style:"line"},
    titlePlacement:"none",hasLegend:false,series:d.curve.series.map((v,i)=>({
      name:v.name,xValues:d.curve.counts,values:v.values,line:{fill:[blue,teal,muted][i],width:3.4,
        style:["solid","dash","dot"][i]},marker:{symbol:["circle","square","triangle"][i],size:4}})),
    xAxis:{min:0,max:126,textStyle:{typeface:font,fontSize:19,fill:muted},majorGridlines:null},
    yAxis:{min:68,max:95,textStyle:{typeface:font,fontSize:19,fill:muted},majorGridlines:{fill:rule,width:1,style:"solid"}},
    chartFill:"#FFFFFF",plotAreaFill:"#FFFFFF",plotAreaLine:{fill:"none",width:0,style:"solid"}});
}
function scoreTable(s,d) {
  const vals=[["Validation measure","Scaled","Raw"],...d.bridge.slice(1).map(r=>[r[0],r[1],r[2]])];
  const t=s.tables.add({rows:3,columns:3,values:vals,left:581,top:244,width:610,height:252,columnWidths:[265,172,173]});
  t.styleOptions={headerRow:false,bandedRows:false};t.borders.assign({fill:rule,width:1,style:"solid"});
  for(let r=0;r<3;r++)for(let c=0;c<3;c++) {
    const cell=t.getCell(r,c);cell.fill=r===0?"#E6EFED":"#FFFFFF";
    cell.text.style={typeface:font,fontSize:25,color:c===2&&r>0?teal:ink,bold:r===0||c===2,verticalAlignment:"middle"};
  }
}
const pages=[
(s,d)=>{
  type(s,"Course","Deep Learning Capstone   /   Topic 58",66,57,595,44,25,{color:teal,bold:true});
  type(s,"Title","Dissecting\nMulti-Head Attention",64,179,650,200,64,{bold:true});
  type(s,"Subtitle","Head pruning in sentiment classification\nand English–German translation",68,399,565,105,30);
  type(s,"Paper","Michel, Levy and Neubig  ·  NeurIPS 2019",68,570,600,44,23,{color:muted});
  type(s,"Team","Group 11",68,624,570,35,22,{color:muted});
  line(s,711,175,1.5,336);
  small(s,"The same word in two contexts",746,175,444);
  type(s,"Phrase one","The ending is satisfying.",746,241,467,59,35,{color:blue});
  type(s,"First reading","Praise",746,300,350,42,27,{color:teal,bold:true});
  line(s,746,367,438,1.2);
  type(s,"Phrase two","The ending is hardly satisfying.",746,390,479,59,32,{color:blue});
  type(s,"Second reading","Criticism",746,454,350,42,27,{color:copper,bold:true});
  return "Start with the two invented sentences. The word satisfying appears in both. Hardly changes how the sentence is read. Attention allows a word representation to take context into account. Michel, Levy and Neubig ask which of those learned routes are still required once training is over. Their original benchmarks were MultiNLI and English–French translation. "+paper;
},
(s,d)=>{
  header(s,"How a word gathers context",2);
  lead(s,"One attention head",64,197,470);
  text(s,"Mechanism","A token is a word or word piece.\nA head compares the current token\nwith each token it can read.",66,251,480,124,28);
  text(s,"Values","It uses those weights to average\nvectors of information, called values.",66,382,485,94,28);
  small(s,"Worked example for the word “good”",575,188,604,blue);
  for(const [j,v] of ["Source","Weight","Value"].entries())small(s,v,[578,802,1005][j],251,[200,170,180][j]);
  line(s,578,291,595,1.5);
  [["not","0.50","(2, 0)"],["very","0.25","(0, 2)"],["good","0.25","(1, 2)"]].forEach((r,i)=>{
    [578,802,1005].forEach((x,j)=>type(s,"Worked value",r[j],x,302+i*52,[200,170,180][j],44,31,{color:j===1?blue:ink}));
  });
  line(s,578,467,595,1.5);
  type(s,"Weighted output","Weighted output",578,491,307,63,32,{bold:true});
  type(s,"Vector","(1.25, 1.00)",904,491,269,63,34,{color:teal,bold:true});
  return "Token means a word or word piece. Every token has a representation. The query is how the current token searches, the keys are what it compares with, and the values are what it receives. The weights are one half, one quarter and one quarter. Multiply each value by its weight and add component by component. The example is constructed and does not come from a trained model. See the worked computation in Figure 1 of the report. https://papers.nips.cc/paper/7181-attention-is-all-you-need";
},
(s,d)=>{
  header(s,"Testing a head after training",3);
  lead(s,"The intervention",64,190,475);
  text(s,"Frozen network","Switch one head off for every token.\nKeep the input and all learned\nweights fixed.",65,257,489,143,28);
  text(s,"Taylor intuition","A gate derivative estimates how\nmuch the loss would change. Rank\nsurviving heads and test the mask.",65,425,480,145,27);
  small(s,"Two projected contributions in one layer",566,184,635,blue);
  boxCaption(s,"Shared representation","Input",564,362,89,54,"white",muted);
  wires(s,[[653,389],[691,389],[691,307],[730,307]]);
  wires(s,[[691,389],[691,469],[730,469]]);
  boxCaption(s,"First contribution","Head 1",731,282,119,51,paleTeal,teal);
  boxCaption(s,"Second contribution","Head 2",731,444,119,51,paleWarm,copper);
  wires(s,[[851,307],[909,307],[948,307]],teal);
  wires(s,[[851,469],[893,469]],copper);
  block(s,"Open contact left",891,465,8,8,"white",copper,2,"ellipse");
  block(s,"Open contact right",933,465,8,8,"white",copper,2,"ellipse");
  s.shapes.add({name:"Open switch blade",geometry:"rect",
    position:{left:888.5,top:452.5,width:44,height:2.7,rotation:-43},
    fill:copper,line:{fill:"none",width:0,style:"solid"}});
  wires(s,[[941,469],[982,469],[982,388],[1023,388]],muted);
  wires(s,[[948,307],[982,307],[982,388],[1023,388]],teal);
  block(s,"Sum",1023,366,44,44,"white",muted,1.4,"ellipse");
  type(s,"Plus","+",1023,366,44,42,30,{align:"center"});
  wires(s,[[1067,388],[1090,388]]);type(s,"Output","Output",1101,363,99,54,27,{bold:true});
  small(s,"On",897,263,60,teal);small(s,"Off",895,497,88,copper);
  return "Multi-head attention concatenates head outputs and projects them. In block-matrix form this is a sum of projected contributions. A scalar gate deletes one term. In the actual layer, the shared bias and residual route remain. The absolute gate derivative is a first-order sensitivity estimate, so we also measure actual removals. For iterative pruning, surviving heads are rescored after a step. "+paper;
},
(s,d)=>{
  header(s,"Two heads reading the same sentence",4);
  type(s,"Probe","“The movie is not perfect,\nbut it is worth watching.”",65,193,478,109,34,{color:blue});
  text(s,"How to read","BERT reads a complete sentence.\nThe outlined row shows where “but”\nreads. [SEP] marks the end.",65,327,476,126,27);
  text(s,"Intervention","Removing either pictured head\nalone leaves the judgment positive.",65,480,483,95,27);
  matrix(s,d.maps[0],560,275,266);
  matrix(s,d.maps[1],902,275,266);
  unit(s,"Columns follow the sentence in the same order in both maps.",563,622,620);
  return "The input is constructed. The special start summary token and sentence-end token are included. For seed 13 the pictured heads had the highest Taylor score in their respective layers. The full model's positive-minus-negative margin was 9.147, versus 9.119 and 8.906 after independently disabling the two heads. A head is removed for every token, so these differences cannot be attributed only to the row for but. The full tensor and rerun are saved in results/illustration_attention.npz and results/probe_interventions.json.";
},
(s,d)=>{
  header(s,"Choosing a removal budget for sentiment",5);
  lead(s,"Movie-review polarity",64,185,477);
  text(s,"Dataset","SST-2 is the binary Stanford\nSentiment Treebank task. Each\nreview excerpt is positive or negative.",64,247,490,132,27);
  text(s,"Separation","128 training examples rank heads.\nA separate 512 choose the budget.\n872 validation sentences test it.",64,416,485,127,27);
  type(s,"Chosen budget","58 of 144 heads removed",64,574,477,56,32,{color:teal,bold:true});
  unit(s,"Validation accuracy (%)",566,153,475);
  plotAccuracy(s,d);
  unit(s,"Heads removed",786,575,219);
  [["Iterative",blue],["Static",teal],["Random",muted]].forEach(([v,c],i)=>{
    line(s,610+i*176,634,22,3,c);small(s,v,644+i*176,617,134,c);
  });
  return "BERT is a bidirectional encoder. It returns one sentiment judgment per review. The main iterative path uses seed 13. The full model got 504/512 on the selection sample. Requiring at least 499 selected 58 removals. At 72 removals it got only 498. No validation sentences were used to choose the pruning budget. The right-hand curves use the same 872 validation labels. Random averages three removal orders. See results/selection.json, results/evaluation.json and https://aclanthology.org/D13-1170/.";
},
(s,d)=>{
  header(s,"What changes behind the accuracy",6);
  small(s,"At 43 removals",65,180,455,teal);
  lead(s,"805 → 805 correct",64,218,490);
  text(s,"Balanced transitions","10 new mistakes and 10 repairs\nleave accuracy unchanged.",65,288,470,81,28);
  small(s,"At the selected 58 removals",65,404,468,teal);
  lead(s,"805 → 796 correct",64,441,490);
  text(s,"Selected estimate","22 new mistakes and 13 repairs.\nAccuracy falls 1.03 percentage points.",65,510,505,87,27);
  small(s,"Positive probability on two negative reviews",601,183,589);
  oldNew(s,"“oh come on.”","0.048","0.634",232,copper);
  line(s,603,389,571,1.2);
  oldNew(s,"“rarely has leukemia looked so\nshimmering and benign.”","0.597","0.156",420,teal);
  return "Both right-hand changes use the selected 58-head mask. Negative is the human reference label on both. Crossing 0.5 upwards introduces a mistake while crossing downwards repairs one. These are the shortest examples in the corresponding transition categories, ties broken by original ID. The paired 95% interval for the accuracy change at 58 is −2.41 to +0.23 percentage points. Source: results/failure_analysis.json and results/analysis.json.";
},
(s,d)=>{
  header(s,"Removing the decoder’s source connection",7);
  lead(s,"English to German",64,192,475);
  text(s,"Translation sample","Multi30k pairs an English image\ncaption with a German translation.\nThe model receives the English text.",64,248,490,133,27);
  text(s,"Access","The decoder can read German words\nalready written. Cross-attention also\nlets it read the English sentence.",64,410,490,133,27);
  small(s,"BLEU loss after removing 24 of 48 heads",585,182,610,blue);
  unit(s,"Same checkpoint and 1,014 validation captions",585,223,607);
  d.roles.forEach((r,i)=>{
    const y=290+i*93,c=[teal,blue,copper][i];
    type(s,"Family",["Encoder self-attention","Decoder self-attention","Cross-attention"][i],585,y,500,42,27,{color:c,bold:true});
    line(s,585,y+54,486,6,"#E7EDEB");line(s,585,y+54,486*r.half_loss_bleu/10,6,c);
    type(s,"BLEU lost",r.half_loss_bleu.toFixed(2),1087,y+26,99,55,31,{color:c,bold:true,align:"right"});
  });
  small(s,"Full model   39.16 BLEU",585,591,568);
  return "BLEU measures corpus overlap of generated translations with the references and penalizes short outputs. Higher is better. Each family has six blocks of eight heads. Removing 24 from only one family always leaves 120 active heads in the whole model. The 9.13-point drop comes from losing access to source states in cross-attention. Complete decoded translations and model weights were not released. https://aclanthology.org/W16-3210/ "+peer;
},
(s,d)=>{
  header(s,"Layer scaling at a fixed removal budget",8);
  lead(s,"One choice changes",64,192,468);
  text(s,"Protocol","Rank once and remove 72 heads.\nWithin each task, the same data and\nloss define both rankings.",64,255,487,131,27);
  text(s,"Scale explanation","Scaling divides each head’s score\nby the norm of the scores in its layer.\nIt can change which layers lose heads.",64,410,495,137,26);
  small(s,"Raw and layer-scaled scores",581,179,610,blue);
  scoreTable(s,d);
  small(s,"Raw gain   +0.27 points accuracy   /   +1.11 BLEU",581,553,628);
  return "We reran six BERT masks to match the translation study's absolute-batch-gradient convention. BERT uses two matched batches of 64 in each of three calibration draws. Raw scores gain zero, four and three correct sentences. The paired interval for the mean BERT gain is −0.42 to +0.99 points. Read the two rows in their own units. Translation gains use unrounded scores. Source: results/integration/bert_score_scaling.json and "+peer;
},
(s,d)=>{
  header(s,"Ranking heads by the decision margin",9);
  lead(s,"Why change the score?",64,180,486);
  text(s,"Margin definition","The margin is the positive class score\nminus the negative class score.\nIts sign determines the label.",64,244,498,129,27);
  text(s,"Concentration","The top five of 128 examples account\nfor 97.0% of loss sensitivity. The top five\nunder margin scoring account for 9.9%.",64,407,496,137,26);
  small(s,"Mean accuracy gain over static loss scoring",582,187,640,blue);
  unit(s,"Paired 95% intervals across the 872 sentences",582,232,620);
  const px=v=>751+(v+.5)*118;
  line(s,px(0),292,1.5,209,muted);
  [[72,.38,-.27,1.03],[115,1.72,.73,2.71]].forEach(([n,v,lo,hi],i)=>{
    const y=335+i*116;
    type(s,"Removal count",n+" removed",582,y-20,170,43,25);
    line(s,px(lo),y,px(hi)-px(lo),3,teal);line(s,px(lo),y-8,2,18,teal);line(s,px(hi),y-8,2,18,teal);
    block(s,"Average gain",px(v)-7,y-6,14,14,teal,"none",0,"ellipse");
    type(s,"Estimate","+"+v.toFixed(2),px(v)-45,y-48,90,37,24,{color:teal,bold:true,align:"center"});
  });
  line(s,px(-.5),514,px(3)-px(-.5),1.5,rule);
  [0,1,2,3].forEach(v=>type(s,"Axis tick",String(v),px(v)-16,524,32,32,21,{color:muted,align:"center"}));
  small(s,"Percentage points",837,574,307);
  return "Differentiating binary cross-entropy gives (p−y) times the margin derivative. Confident correct examples can have tiny loss derivatives. We rank by the absolute margin derivative and hold all other choices fixed. The highest budget improves mean accuracy from 86.05% to 87.77%. These paired intervals describe the three realized calibration masks and evaluation sentences. Source: results/analysis.json, results/calibration_analysis.json and research/protocol_amendment.json.";
},
(s,d)=>{
  header(s,"What head removal changes",10);
  small(s,"Sentiment classification",66,193,492,teal);
  lead(s,"Which judgments change?",65,237,517);
  text(s,"Sentiment finding","The same accuracy can conceal\nopposite changes on individual reviews.\nPairing predictions reveals them.",66,314,522,137,29);
  text(s,"Computational finding","Physically removing 58 heads gives\na 1.06–1.15× CPU speedup across\nfour measured input shapes.",66,500,530,127,25);
  line(s,615,186,1.5,430);
  small(s,"Caption translation",658,193,495,copper);
  lead(s,"Which connection is lost?",657,237,560);
  text(s,"Translation finding","Cross-attention carries English source\ninformation into the German decoder.\nRemoving half this route costs 9.13 BLEU.",657,314,558,137,27);
  text(s,"Scope","Each task uses one trained checkpoint.\nAll removal experiments concern inference\nafter training.",657,501,554,125,25);
  return "Head count is an incomplete description of the intervention. Decide which predictions to preserve, identify the relevant pathway, and test actual removal. BERT predictions and CPU timings are available per configuration; translation uses one archived checkpoint's corpus summaries. The report gives methods, the language examples, and a matched comparison of scoring rules. Assigned paper: "+paper+"  Translation study: "+peer;
}
];

export async function editBatch({presentation,input}) {
  if(presentation.slides.items.length!==10) throw Error("Expected ten course slides");
  for(let i=input.start;i<input.end;i++){
    const s=presentation.slides.items[i];
    const old=await presentation.inspect({select:"$.slides["+i+"].elements[*]",include:["id"]});
    if(old.records.length)presentation.delete(old.records.map(r=>r.id));
    s.background.fill="#FFFFFF";
    s.speakerNotes.text=pages[i](s,input.data);
  }
  return {first:input.start+1,last:input.end,count:presentation.slides.items.length};
}
export async function buildBatch({presentation,input}){
  for(let i=input.start;i<input.end;i++){
    const s=presentation.slides.add({width:1280,height:720});
    s.background.fill="#FFFFFF";
    s.speakerNotes.text=pages[i](s,input.data);
  }
}
