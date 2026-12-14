// 全画面共通の「上部固定パンくず＋戻るボタン」（2026-12-11）
// 各画面の <head> か <body> 末尾で <script src="nav.js"></script> として読み込む。
(() => {
  const CSS = `
    #topNav {
      position: sticky; top: 0; z-index: 15;
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      min-height: 46px; padding: 6px 14px;
      background: #0a0c10; border-bottom: 1px solid #2b303b;
      color: #e8e8ec; font: 15px/1.4 system-ui, "Hiragino Sans", "Yu Gothic UI", "Meiryo", sans-serif;
      box-sizing: border-box;
    }
    #topNav .tn-back {
      display: inline-flex; align-items: center; gap: 6px;
      min-height: 36px; padding: 0 14px; border-radius: 8px;
      background: #233856; border: 1px solid #4fa3ff; color: #fff;
      text-decoration: none; font-weight: 600; font-size: 14px; cursor: pointer;
      white-space: nowrap;
    }
    #topNav .tn-back:hover { background: #2d4c78; }
    #topNav .tn-crumb {
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
      font-size: 14px; color: #9aa; min-width: 0;
    }
    #topNav .tn-crumb a {
      color: #7fb8ff; text-decoration: none; padding: 4px 6px; border-radius: 6px;
    }
    #topNav .tn-crumb a:hover { background: #1e2430; text-decoration: underline; }
    #topNav .tn-sep { color: #5c6370; user-select: none; }
    #topNav .tn-cur { color: #f0f2f5; font-weight: 600; padding: 4px 4px; }
    @media (any-pointer: coarse) {
      #topNav { padding: 8px 14px; }
      #topNav .tn-back { min-height: 42px; padding: 0 16px; font-size: 15px; }
      #topNav .tn-crumb a { padding: 6px 8px; }
    }
  `;

  function esc(s) {
    return String(s ?? "").replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));
  }

  function detect(overrideWork) {
    const file = decodeURIComponent(location.pathname.split("/").pop() || "");
    const sp = new URLSearchParams(location.search);
    const work = overrideWork !== undefined ? overrideWork : (sp.get("work") || sp.get("project") || "");
    const kind = sp.get("kind") || "";
    const topUrl = "index.html";
    const homeUrl = work ? `home.html?work=${encodeURIComponent(work)}` : topUrl;

    // 1階層目: 曲を選ぶ
    if (file === "index.html") {
      return {
        backHref: null,
        backLabel: null,
        crumbs: [{ label: "曲を選ぶ" }]
      };
    }

    // 2階層目: 編集ホーム
    if (file === "home.html") {
      return {
        backHref: topUrl,
        backLabel: "← 曲選択へ",
        crumbs: work
          ? [{ label: "曲を選ぶ", href: topUrl }, { label: `${work}（編集ホーム）` }]
          : [{ label: "曲を選ぶ", href: topUrl }, { label: "編集ホーム" }]
      };
    }

    // 3階層目: 各作成画面
    let pageName = document.title || file.replace(/\.html$/i, "");
    if (file === "trim.html") pageName = "1. 動画のトリミング";
    else if (file === "register.html") pageName = "3. 人の登録";
    else if (file === "clash.html") pageName = "3. 登録の知らせを確認";
    else if (file === "verify.html") pageName = kind === "自信が持てない" ? "5.5 自信が持てない所の確認" : "3.5 同じ人かの確認";
    else if (file === "floor.html") pageName = "4. 床のマスを合わせる";
    else if (file === "editor.html") pageName = work ? "6. フォーメーション編集" : "フォーメーション編集（本体）";

    if (work) {
      return {
        backHref: homeUrl,
        backLabel: "← 編集ホームへ",
        crumbs: [
          { label: "曲を選ぶ", href: topUrl },
          { label: `${work}（編集ホーム）`, href: homeUrl },
          { label: pageName }
        ]
      };
    }
    return {
      backHref: topUrl,
      backLabel: "← 曲選択へ",
      crumbs: [
        { label: "曲を選ぶ", href: topUrl },
        { label: pageName }
      ]
    };
  }

  function render(overrideWork) {
    let nav = document.getElementById("topNav");
    if (!nav) {
      const st = document.createElement("style");
      st.textContent = CSS;
      document.head.appendChild(st);
      nav = document.createElement("nav");
      nav.id = "topNav";
      nav.setAttribute("aria-label", "階層ナビゲーション");
      document.body.insertBefore(nav, document.body.firstChild);
    }
    const info = detect(overrideWork);
    const backHtml = info.backHref
      ? `<a class="tn-back" href="${esc(info.backHref)}">${esc(info.backLabel)}</a>`
      : "";
    const crumbHtml = info.crumbs.map((c, i) => {
      const sep = i > 0 ? `<span class="tn-sep" aria-hidden="true">›</span>` : "";
      if (c.href) return `${sep}<a href="${esc(c.href)}">${esc(c.label)}</a>`;
      return `${sep}<span class="tn-cur" aria-current="page">${esc(c.label)}</span>`;
    }).join("");
    nav.innerHTML = `${backHtml}<div class="tn-crumb">${crumbHtml}</div>`;
  }

  window.updateTopNav = render;
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => render());
  } else {
    render();
  }
})();
