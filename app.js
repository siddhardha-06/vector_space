// Matrix Spaces app logic (moved from inline)
// Helpers
function cloneMatrix(M){return M.map(r=>r.slice())}
// Use a small tolerance to treat tiny floats as zero and avoid instability
function isZero(x, eps = 1e-10){ return Math.abs(x) < eps; }
function formatNum(x){ if (isZero(x)) return '0'; if (Math.abs(x - Math.round(x)) < 1e-9) return String(Math.round(x)); return (Math.round(x*1e6)/1e6).toString(); }
function matrixToLatex(M){ if(!M||M.length===0) return '\\begin{bmatrix}\\end{bmatrix}'; return '\\begin{bmatrix}'+M.map(r=>r.map(formatNum).join(' & ')).join('\\\\')+'\\end{bmatrix}'; }
function vectorToLatex(v){ return '\\begin{bmatrix}'+v.map(formatNum).join('\\\\')+'\\end{bmatrix}'; }

// Core computations
function computeRref(A){
  // Robust RREF implementation.
  // Rules implemented:
  // - Do not assume pivot at matrix[row][row].
  // - For each pivot row, scan columns left-to-right and pick the first column
  //   that has a non-zero entry in some unused row and has not been used as a pivot.
  // - Handle rectangular matrices and skip zero columns.
  // - Track pivot columns and original row indices.
  // - Produce reduced row echelon form (zeros above and below pivots).

  const M = cloneMatrix(A);
  const m = M.length;
  const n = (M[0] && M[0].length) ? M[0].length : 0;

  // Map to track original row indices through row swaps
  const rowMap = Array.from({length: m}, (_, i) => i);

  const pivots = []; // pivot column indices
  const pivotRowOriginals = [];

  let pivotRow = 0; // current row where we'll place pivot

  // Keep track of which columns have been used as pivot
  const usedCols = Array(n).fill(false);

  for(let col = 0; col < n && pivotRow < m; col++){
    // If this column is already used as pivot, skip (shouldn't happen here)
    if(usedCols[col]) continue;

    // Find a row at or below pivotRow with a non-zero in this column
    let sel = -1;
    for(let r = pivotRow; r < m; r++){
      if(!isZero(M[r][col])){ sel = r; break; }
    }

    if(sel === -1){
      // No pivot in this column; move to next column
      continue;
    }

    // Swap selected row up to pivotRow if needed
    if(sel !== pivotRow){
      const tmp = M[sel]; M[sel] = M[pivotRow]; M[pivotRow] = tmp;
      const tmap = rowMap[sel]; rowMap[sel] = rowMap[pivotRow]; rowMap[pivotRow] = tmap;
    }

    // Now M[pivotRow][col] is the pivot value
    let pivotVal = M[pivotRow][col];

    // Scale pivot row to make pivot 1 if it's not already 1 (within tolerance)
    if(!isZero(pivotVal - 1)){
      const inv = 1 / pivotVal;
      for(let j = col; j < n; j++) M[pivotRow][j] *= inv;
      pivotVal = M[pivotRow][col];
    }

    // Eliminate this column in all other rows (make zeros above and below)
    for(let r = 0; r < m; r++){
      if(r === pivotRow) continue;
      const factor = M[r][col];
      if(!isZero(factor)){
        for(let j = col; j < n; j++){
          M[r][j] -= factor * M[pivotRow][j];
        }
      }
    }

    // Record pivot
    pivots.push(col);
    pivotRowOriginals.push(rowMap[pivotRow]);
    usedCols[col] = true;
    pivotRow++;
  }

  // Clean tiny near-zero values
  for(let i = 0; i < m; i++){
    for(let j = 0; j < n; j++){
      if(isZero(M[i][j])) M[i][j] = 0;
    }
  }

  return { rref: M, pivots, pivotRowOriginals };
}

function transpose(A){ if(A.length===0) return []; const m=A.length,n=A[0].length; const B=Array.from({length:n},()=>Array(m).fill(0)); for(let i=0;i<m;i++)for(let j=0;j<n;j++)B[j][i]=A[i][j]; return B; }

let lastOriginal = null; let lastRrefResult = null;
function rrefCached(A){ const key = JSON.stringify(A); if(lastOriginal === key && lastRrefResult) return lastRrefResult; lastOriginal = key; lastRrefResult = computeRref(A); return lastRrefResult; }

function findRowSpace(A){ const {rref} = rrefCached(A); return rref.filter(r => r.some(v => !isZero(v))).map(r=>r.slice()); }
function findRowSpaceOriginal(A){ const res = rrefCached(A); const idx = res.pivotRowOriginals || []; return idx.map(i=>A[i].slice()); }
function findColumnSpace(A){ const {pivots} = rrefCached(A); return pivots.map(c=>A.map(r=>r[c])); }
function findNullSpace(A){
  const m = A.length, n = A[0]?A[0].length:0;
  const {rref: R, pivots} = rrefCached(A);
  const isPivot = Array(n).fill(false);
  pivots.forEach(c => isPivot[c] = true);
  const freeVars = [];
  for(let j=0;j<n;j++) if(!isPivot[j]) freeVars.push(j);
  if(freeVars.length===0) return {basis:[], paramCount:0, freeVars:[], pivotVars: pivots.slice()};
  const basis = [];
  for(const free of freeVars){
    const vec = Array(n).fill(0);
    vec[free] = 1;
    for(let i=0;i<pivots.length;i++){
      const pcol = pivots[i];
      vec[pcol] = - (R[i][free] || 0);
    }
    basis.push(vec);
  }
  return {basis, paramCount: freeVars.length, freeVars, pivotVars: pivots.slice()};
}
function findLeftNullSpace(A){ return findNullSpace(transpose(A)); }


// UI helpers
async function ensureMathJaxReady(){
  if(window.MathJax && MathJax.startup && MathJax.startup.promise) return MathJax.startup.promise;
  // fallback: poll for typesetPromise
  return new Promise((resolve)=>{
    let tries = 0; const t = setInterval(()=>{
      if(window.MathJax && MathJax.typesetPromise){ clearInterval(t); resolve(); }
      tries++; if(tries>50){ clearInterval(t); resolve(); }
    },100);
  });
}

async function renderLatexIn(el, latex, display=false){
  const wrapped = display ? `\\[${latex}\\]` : `\\(${latex}\\)`;
  el.innerHTML = wrapped;
  try{
    await ensureMathJaxReady();
    if(window.MathJax && MathJax.typesetPromise) await MathJax.typesetPromise([el]);
  }catch(e){ console.warn('MathJax typeset failed', e); }
}

function getMatrixInput(){ const wrap = document.getElementById('matrixWrap'); const inputs = wrap.querySelectorAll('input.matrix-cell'); if(inputs.length===0) return []; const rows = parseInt(document.getElementById('rows').value,10); const cols = parseInt(document.getElementById('cols').value,10); const M = Array.from({length:rows},()=>Array(cols).fill(0)); let i=0; for(let r=0;r<rows;r++){ for(let c=0;c<cols;c++){ const v = inputs[i++].value.trim(); const n = v.length===0?0:Number(v); if(Number.isNaN(n)) throw new Error('Invalid number at row '+(r+1)+', col '+(c+1)); M[r][c] = n; } } return M; }

function buildMatrixUI(){ const rows = Math.max(1, parseInt(document.getElementById('rows').value,10)||1); const cols = Math.max(1, parseInt(document.getElementById('cols').value,10)||1); const wrap = document.getElementById('matrixWrap'); wrap.innerHTML=''; const tbl = document.createElement('table'); tbl.className='matrix'; for(let r=0;r<rows;r++){ const tr=document.createElement('tr'); for(let c=0;c<cols;c++){ const td=document.createElement('td'); const cont=document.createElement('div'); cont.className='cell'; const inp=document.createElement('input'); inp.className='matrix-cell'; inp.type='text'; inp.placeholder='0'; cont.appendChild(inp); td.appendChild(cont); tr.appendChild(td); } tbl.appendChild(tr);} wrap.appendChild(tbl); }

async function showResults(A){
  lastOriginal=null; lastRrefResult=null;
  const rrefRes = computeRref(A);
  lastRrefResult=rrefRes; lastOriginal=JSON.stringify(A);
  const R = rrefRes.rref;

  // RREF
  const rrefEl = document.getElementById('rrefOutput');
  rrefEl.innerHTML = '<strong>RREF:</strong> <span class="math-block"></span>';
  await renderLatexIn(rrefEl.querySelector('.math-block'), matrixToLatex(R), true);

  // Row Space (nonzero rows of RREF)
  const rows = findRowSpace(A);
  const rowEl = document.getElementById('rowSpace');
  if(rows.length===0) rowEl.innerHTML = '<strong>Row Space:</strong> { } (zero)';
  else{
    rowEl.innerHTML = '<strong>Row Space — basis:</strong> <span class="math-block"></span>';
    await renderLatexIn(rowEl.querySelector('.math-block'), '\{'+rows.map(r=>matrixToLatex([r])).join(',\\;')+'\}', true);
  }
  // Row Space from original matrix (rows of A corresponding to pivot rows in RREF)
  const rowOrig = findRowSpaceOriginal(A);
  const rowOrigEl = document.createElement('div');
  rowOrigEl.className = 'output';
  if(rowOrig.length===0){
    rowOrigEl.innerHTML = '<strong>Row Space — basis (from original matrix):</strong> { }';
  } else {
    rowOrigEl.innerHTML = '<strong>Row Space — basis (from original matrix):</strong> <span class="math-block"></span>';
    await renderLatexIn(rowOrigEl.querySelector('.math-block'), '\{'+rowOrig.map(r=>matrixToLatex([r])).join(',\\;')+'\}', true);
  }
  // insert after rowEl
  rowEl.parentNode.insertBefore(rowOrigEl, rowEl.nextSibling);

  // Column Space
  const cols = findColumnSpace(A);
  const colEl = document.getElementById('colSpace');
  if(cols.length===0) colEl.innerHTML = '<strong>Column Space:</strong> { } (zero)';
  else{
    colEl.innerHTML = '<strong>Column Space — basis (from original matrix):</strong> <span class="math-block"></span>';
    await renderLatexIn(colEl.querySelector('.math-block'), '\\{'+cols.map(c=>matrixToLatex(c.map(v=>[v]))).join(',\\;')+'\\}', true);
  }

  // Null Space
  const nullRes = findNullSpace(A);
  const nullEl = document.getElementById('nullSpace');
  if(nullRes.basis.length===0){
    nullEl.innerHTML = '<strong>Null Space:</strong> {0} (trivial)';
  } else {
    nullEl.innerHTML = '<strong>Null Space — parameters:</strong> <div class="math-inline var-list"></div> <span class="math-block"></span>';
    const varListEl = nullEl.querySelector('.var-list');
    const freeList = nullRes.freeVars.map(i => `x_{${i+1}}`).join(', \\;');
    const pivList = (nullRes.pivotVars||[]).map(i => `x_{${i+1}}`).join(', \\;');
    const varLatex = `\\text{Free variables: } ${freeList}\\\\ \\text{Pivot variables: } ${pivList}`;
    await renderLatexIn(varListEl, varLatex, false);
    await renderLatexIn(nullEl.querySelector('.math-block'), '\\{'+nullRes.basis.map(v=>vectorToLatex(v)).join(',\\;')+'\\}', true);
  }

  // Left Null Space
  const leftRes = findLeftNullSpace(A);
  const leftEl = document.getElementById('leftNull');
  if(leftRes.basis.length===0) leftEl.innerHTML = '<strong>Left Null Space:</strong> {0} (trivial)';
  else{
    leftEl.innerHTML = '<strong>Left Null Space — basis:</strong> <span class="math-block"></span>';
    await renderLatexIn(leftEl.querySelector('.math-block'), '\\{'+leftRes.basis.map(v=>vectorToLatex(v)).join(',\\;')+'\\}', true);
  }

  // Left/Right inverse UI removed per request

}

// Wire up events
document.getElementById('build').addEventListener('click', ()=>buildMatrixUI());
document.getElementById('compute').addEventListener('click', ()=>{ try{ const A = getMatrixInput(); if(A.length===0) throw new Error('Empty matrix'); showResults(A); }catch(e){ alert('Error: '+e.message); }});

document.getElementById('example').addEventListener('click', ()=>{ document.getElementById('rows').value = 3; document.getElementById('cols').value = 4; buildMatrixUI(); const vals = [ [1,2,3,4],[2,4,6,8],[1,0,-1,2] ]; const inputs = document.querySelectorAll('input.matrix-cell'); let i=0; for(let r=0;r<vals.length;r++) for(let c=0;c<vals[0].length;c++) inputs[i++].value = vals[r][c]; });
document.getElementById('clear').addEventListener('click', ()=>{
  buildMatrixUI();
  document.getElementById('rrefOutput').innerHTML='';
  document.getElementById('rowSpace').innerHTML='';
  document.getElementById('colSpace').innerHTML='';
  document.getElementById('nullSpace').innerHTML='';
  document.getElementById('leftNull').innerHTML='';
 
});

// initial build
buildMatrixUI();

// export API
window.getMatrixInput = getMatrixInput;
window.rref = function(A){ return computeRref(A).rref; };
window.findRowSpace = findRowSpace;
window.findColumnSpace = findColumnSpace;
window.findNullSpace = findNullSpace;
window.findLeftNullSpace = findLeftNullSpace;
// left/right inverse functions removed
