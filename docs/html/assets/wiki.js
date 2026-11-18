/* Navigazione della guida ARSIAL.
   Per aggiungere una pagina: una riga in PAGINE (file, titolo, sezione, parole per la ricerca)
   e un file .html con la stessa struttura delle altre (nav.wiki vuoto, main, aside.toc). */
const PAGINE = [
  {file:'index.html', titolo:'Home', sezione:'Inizio',
   parole:'introduzione cosa fa libreria comandi essenziali percorso lettura'},
  {file:'installazione.html', titolo:'Installazione e percorsi', sezione:'Primi passi',
   parole:'pip install imposta_percorsi leggi_percorsi config.json grezzi dati cartelle GRAN SITI txt'},
  {file:'importare.html', titolo:'Importare i dati grezzi', sezione:'Primi passi',
   parole:'setup_data importa_anno sovrascrivi flag 99 ora UTC inizio ora zeri notturni ETo nc NetCDF'},
  {file:'cubo.html', titolo:'Il cubo', sezione:'Primi passi',
   parole:'carica_cubo anni_disponibili Cubo dati tempi variabili cod_stazione meta lat lon alt attributi provincia indice_stazione indice_variabile NaN memoria'},
  {file:'esplorare.html', titolo:'Esplorare i dati', sezione:'Usare i dati',
   parole:'mappa_stazioni estrai np.ix_ DataFrame profilo_mensile evidenzia_anni unisci_stazioni mappa_disponibilita dismesse'},
  {file:'catalogo.html', titolo:'Catalogo delle variabili', sezione:'Usare i dati',
   parole:'VARIABILI_CUBO leggi_specifica SpecVariabile variabili_senza_specifica unita aggregazione somma media max min'},
  {file:'aggregare.html', titolo:'Aggregare: giorno e mese', sezione:'Usare i dati',
   parole:'aggrega frequenza D M frac_min copertura fasce 20 ore mensile_per_anno statistiche_profilo_mensile percentili'},
  {file:'indici.html', titolo:'Indici standardizzati', sezione:'Usare i dati',
   parole:'SPI SPEI z-score f_gamma f_pearson3 f_gaussian f_spi f_spei f_zscore standardizza_serie calendario_mensile calendario_annuale m_cal stride baseline gamma adatta_distribuzione KS Drought-Scan'},
  {file:'qualita-strumenti.html', titolo:'Qualità: strumenti', sezione:'Qualità dei dati',
   parole:'buchi bordi analisi_buchi elenco_buchi analisi_buchi_stratificata nan_per_elevazione energia_persa_giorni concentrazione_buchi gruppi_sensori plot_mancanti_mensili plot_tipi_buchi plot_ora_mese plot_concentrazione_stazioni VARIABILI_BUCHI'},
  {file:'qualita-risultati.html', titolo:'Qualità: risultati', sezione:'Qualità dei dati',
   parole:'quadro generale ora di inizio stagione PAR concentrazione elevazione solare pioggia radiazione gruppi sensori energia persa'},
  {file:'qualita-decisioni.html', titolo:'Qualità: decisioni e punti aperti', sezione:'Qualità dei dati',
   parole:'zero notturno riempimento 1 ora regole validita giornaliera buchi sintetici limiti punti aperti'},
  {file:'riferimento.html', titolo:'Riferimento delle funzioni', sezione:'Riferimento',
   parole:'API elenco funzioni firme argomenti ritorna'},
  {file:'problemi.html', titolo:'Problemi frequenti', sezione:'Riferimento',
   parole:'errori ValueError Percorso grezzi non impostato Cubo mancante rifallo Variabile assente Stazione assente flag 99'},
];

(function(){
  const qui = location.pathname.split('/').pop() || 'index.html';
  const io = PAGINE.findIndex(p => p.file === qui);
  const nav = document.querySelector('nav.wiki');
  const main = document.querySelector('main');
  const toc = document.querySelector('aside.toc');

  // --- barra laterale -------------------------------------------------------
  let html = '<a class="marchio" href="index.html">Libreria ARSIAL</a><div class="marchio-sub">Guida d\'uso</div>' +
    '<button class="apri" type="button" aria-expanded="false">Menu</button>' +
    '<input class="cerca" type="search" placeholder="Cerca (es. aggrega, SPI)…" aria-label="Cerca nella guida">' +
    '<ul class="risultati"></ul><div class="voci">';
  let sez = null;
  PAGINE.forEach(p => {
    if (p.sezione !== sez) { sez = p.sezione; html += `<div class="sezione">${sez}</div>`; }
    html += `<a class="voce" href="${p.file}"${p.file === qui ? ' aria-current="page"' : ''}>${p.titolo}</a>`;
  });
  nav.innerHTML = html + '</div>';
  const apri = nav.querySelector('.apri');
  apri.onclick = () => { nav.classList.toggle('aperto'); apri.setAttribute('aria-expanded', nav.classList.contains('aperto')); };

  // --- ricerca: titoli, parole chiave e titoli dei paragrafi della pagina corrente ---------
  const campo = nav.querySelector('.cerca'), lista = nav.querySelector('.risultati');
  const norm = s => s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
  const titoliQui = [...main.querySelectorAll('h2, h3')];
  campo.addEventListener('input', () => {
    const q = norm(campo.value.trim());
    if (!q) { lista.innerHTML = ''; return; }
    const parti = q.split(/\s+/);
    const trovate = PAGINE.filter(p => parti.every(t => norm(p.titolo + ' ' + p.parole + ' ' + p.sezione).includes(t)))
      .map(p => `<a href="${p.file}">${p.titolo}<small>${p.sezione}</small></a>`);
    const quiDentro = titoliQui.filter(h => parti.every(t => norm(h.textContent).includes(t)))
      .map(h => `<a href="#${h.id}">${h.textContent}<small>in questa pagina</small></a>`);
    const tutte = [...quiDentro, ...trovate];
    lista.innerHTML = tutte.length ? tutte.map(a => `<li>${a}</li>`).join('')
                                   : '<li><a><small>Nessun risultato</small></a></li>';
  });
  campo.addEventListener('keydown', e => {
    if (e.key === 'Enter') { const a = lista.querySelector('a[href]'); if (a) location.href = a.getAttribute('href'); }
    if (e.key === 'Escape') { campo.value = ''; lista.innerHTML = ''; }
  });
  document.addEventListener('keydown', e => {
    if (e.key === '/' && document.activeElement !== campo) { e.preventDefault(); campo.focus(); }
  });

  // --- percorso (briciole) ----------------------------------------------------
  const h1 = main.querySelector('h1');
  if (io > 0 && h1) {
    const b = document.createElement('div');
    b.className = 'briciole';
    b.innerHTML = `<a href="index.html">Home</a> › ${PAGINE[io].sezione}`;
    h1.before(b);
  }

  // --- ancore e indice della pagina ---------------------------------------
  const slug = s => norm(s).replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const usati = {};
  titoliQui.forEach(h => {
    if (!h.id) { let id = slug(h.textContent); usati[id] = (usati[id] || 0) + 1; h.id = usati[id] > 1 ? id + '-' + usati[id] : id; }
  });
  if (location.hash) { const t = document.getElementById(decodeURIComponent(location.hash.slice(1))); if (t) t.scrollIntoView(); }
  if (toc) {
    toc.innerHTML = titoliQui.length ? '<h4>In questa pagina</h4>' + titoliQui.map(h =>
      `<a href="#${h.id}" class="${h.tagName.toLowerCase()}">${h.textContent}</a>`).join('') : '';
    const link = [...toc.querySelectorAll('a')];
    const oss = new IntersectionObserver(voci => {
      voci.forEach(v => { if (v.isIntersecting) {
        link.forEach(a => a.classList.toggle('attivo', a.getAttribute('href') === '#' + v.target.id));
      }});
    }, {rootMargin: '0px 0px -75% 0px'});
    titoliQui.forEach(h => oss.observe(h));
  }

  // --- precedente / successiva ------------------------------------------------
  if (io >= 0) {
    const prec = PAGINE[io - 1], succ = PAGINE[io + 1];
    const p = document.createElement('div');
    p.className = 'piede';
    p.innerHTML = (prec ? `<a href="${prec.file}"><small>‹ Precedente</small>${prec.titolo}</a>` : '') +
                  (succ ? `<a class="succ" href="${succ.file}"><small>Successiva ›</small>${succ.titolo}</a>` : '');
    main.appendChild(p);
  }

  // --- codice: colori e pulsante "copia" -------------------------------------
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const KW = /\b(import|from|as|for|in|if|else|elif|def|return|None|True|False|and|or|not|with|print)\b/g;
  document.querySelectorAll('pre > code').forEach(c => {
    const testo = c.textContent;
    if (!c.parentElement.classList.contains('uscita') && !c.classList.contains('testo')) {
      // un token alla volta: stringhe, commenti, numeri; il resto passa per le parole chiave
      c.innerHTML = testo.split(/("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|#[^\n]*|\b\d[\d_.]*\b)/g).map((t, i) => {
        if (i % 2 === 0) return esc(t).replace(KW, '<span class="tk-kw">$1</span>');
        if (t[0] === '#') return `<span class="tk-com">${esc(t)}</span>`;
        if (t[0] === '"' || t[0] === "'") return `<span class="tk-str">${esc(t)}</span>`;
        return `<span class="tk-num">${esc(t)}</span>`;
      }).join('');
    }
    if (c.parentElement.classList.contains('uscita')) return;
    const b = document.createElement('button');
    b.className = 'copia'; b.type = 'button'; b.textContent = 'Copia';
    b.onclick = () => {
      const fatto = () => { b.textContent = 'Copiato'; setTimeout(() => b.textContent = 'Copia', 1200); };
      if (navigator.clipboard) navigator.clipboard.writeText(testo).then(fatto, fatto);
    };
    c.parentElement.appendChild(b);
  });
})();
