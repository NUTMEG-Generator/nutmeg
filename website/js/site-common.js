(function () {
  "use strict";

  function initStickyHeader() {
    var header = document.querySelector(".site-header");
    if (!header) return;

    function update() {
      var scrolled = window.scrollY > 12;
      header.setAttribute("data-scrolled", scrolled ? "true" : "false");
    }

    update();
    window.addEventListener("scroll", update, { passive: true });
  }

  function initMobileNav() {
    var toggle = document.querySelector(".nav-toggle");
    var drawer = document.getElementById("mobile-nav-drawer");
    if (!toggle || !drawer) return;

    function setOpen(open) {
      drawer.classList.toggle("is-open", open);
      drawer.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      var label = toggle.querySelector("[data-nav-label]");
      if (label) {
        label.textContent = open ? "Close" : "Menu";
      }
    }

    setOpen(false);

    toggle.addEventListener("click", function () {
      var currentlyOpen = toggle.getAttribute("aria-expanded") === "true";
      setOpen(!currentlyOpen);
    });

    drawer.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", function () {
        setOpen(false);
      });
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
        setOpen(false);
        toggle.focus();
      }
    });

    window.addEventListener("resize", function () {
      if (window.innerWidth > 860 && toggle.getAttribute("aria-expanded") === "true") {
        setOpen(false);
      }
    });
  }

  function execCommandCopy(text) {
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.setAttribute("aria-hidden", "true");
      area.style.position = "fixed";
      area.style.top = "0";
      area.style.left = "-9999px";
      area.style.opacity = "0";
      document.body.appendChild(area);
      var prevFocus = document.activeElement;
      try {
        if (typeof area.focus === "function") {
          area.focus({ preventScroll: true });
        }
        area.select();
        area.setSelectionRange(0, text.length);
        var ok = document.execCommand("copy");
        if (ok) resolve();
        else reject(new Error("Copy command failed"));
      } catch (err) {
        reject(err);
      } finally {
        document.body.removeChild(area);
        if (prevFocus && typeof prevFocus.focus === "function") {
          prevFocus.focus({ preventScroll: true });
        }
      }
    });
  }

  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function" && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(function () {
        return execCommandCopy(text);
      });
    }
    return execCommandCopy(text);
  }

  function showCopiedFeedback(btn, originalLabel) {
    btn.setAttribute("data-copied", "true");
    btn.textContent = "Copied";
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(function () {
      btn.removeAttribute("data-copied");
      btn.textContent = originalLabel;
    }, 1800);
  }

  function initCopyButtons() {
    document.addEventListener("click", function (e) {
      var btn = e.target.closest("[data-copy-target], [data-copy-text]");
      if (!btn) return;

      var text = "";
      var targetId = btn.getAttribute("data-copy-target");
      if (targetId) {
        var target = document.getElementById(targetId);
        if (!target) return;
        text = target.textContent || "";
      } else {
        text = btn.getAttribute("data-copy-text") || "";
      }

      if (!text.trim()) return;

      var originalLabel = btn.getAttribute("data-original-label") || btn.textContent;
      btn.setAttribute("data-original-label", originalLabel);

      copyText(text.trim()).then(function () {
        showCopiedFeedback(btn, originalLabel);
      }).catch(function () {
        /* Fallback attempt directly inside click handler chain before reporting failure */
        execCommandCopy(text.trim()).then(function () {
          showCopiedFeedback(btn, originalLabel);
        }).catch(function () {
          btn.textContent = "Copy failed";
          clearTimeout(btn._copyTimer);
          btn._copyTimer = setTimeout(function () {
            btn.textContent = originalLabel;
          }, 1800);
        });
      });
    });
  }

  function initTabGroups() {
    var groups = document.querySelectorAll("[data-tabs]");
    groups.forEach(function (group) {
      var tabs = Array.from(group.querySelectorAll('[role="tab"]'));
      if (!tabs.length) return;

      var prevBtn = group.querySelector("[data-tabs-prev]");
      var nextBtn = group.querySelector("[data-tabs-next]");
      var counter = group.querySelector("[data-tabs-counter]");

      var currentIndex = tabs.findIndex(function (t) {
        return t.getAttribute("aria-selected") === "true" || t.classList.contains("is-active");
      });
      if (currentIndex < 0) currentIndex = 0;

      function activate(index, moveFocus) {
        currentIndex = (index + tabs.length) % tabs.length;
        tabs.forEach(function (tab, i) {
          var active = i === currentIndex;
          tab.setAttribute("aria-selected", String(active));
          tab.classList.toggle("is-active", active);
          tab.setAttribute("tabindex", active ? "0" : "-1");

          var panelId = tab.getAttribute("aria-controls");
          if (panelId) {
            var panel = document.getElementById(panelId);
            if (panel) {
              panel.hidden = !active;
            }
          }
        });

        if (counter) {
          counter.textContent = (currentIndex + 1) + " / " + tabs.length;
        }

        if (moveFocus) {
          tabs[currentIndex].focus();
        }

        group.dispatchEvent(new CustomEvent("nutmeg:tabchange", {
          bubbles: true,
          detail: { index: currentIndex, tab: tabs[currentIndex] }
        }));
      }

      tabs.forEach(function (tab, i) {
        tab.addEventListener("click", function () {
          activate(i, false);
        });

        tab.addEventListener("keydown", function (e) {
          if (e.key === "ArrowRight") {
            e.preventDefault();
            activate(currentIndex + 1, true);
          } else if (e.key === "ArrowLeft") {
            e.preventDefault();
            activate(currentIndex - 1, true);
          } else if (e.key === "Home") {
            e.preventDefault();
            activate(0, true);
          } else if (e.key === "End") {
            e.preventDefault();
            activate(tabs.length - 1, true);
          }
        });
      });

      if (prevBtn) {
        prevBtn.addEventListener("click", function () {
          activate(currentIndex - 1, false);
        });
      }

      if (nextBtn) {
        nextBtn.addEventListener("click", function () {
          activate(currentIndex + 1, false);
        });
      }

      activate(currentIndex, false);
    });
  }

  /* Shared accessible figure lightbox modal */
  var lightboxState = {
    el: null,
    items: [],
    index: 0,
    zoomed: false,
    lastFocus: null
  };

  function ensureLightbox() {
    if (lightboxState.el) return lightboxState.el;

    var modal = document.createElement("div");
    modal.className = "lightbox";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.setAttribute("aria-labelledby", "nutmeg-lightbox-title");
    modal.hidden = true;

    modal.innerHTML = [
      '<div class="lightbox-bar">',
      '  <div class="lightbox-title" id="nutmeg-lightbox-title"></div>',
      '  <div class="lightbox-actions">',
      '    <button type="button" class="lightbox-btn" data-lb-prev aria-label="Previous figure">Prev</button>',
      '    <button type="button" class="lightbox-btn" data-lb-next aria-label="Next figure">Next</button>',
      '    <button type="button" class="lightbox-btn" data-lb-zoom aria-pressed="false">Zoom in</button>',
      '    <button type="button" class="lightbox-btn" data-lb-close aria-label="Close figure viewer">Close</button>',
      '  </div>',
      '</div>',
      '<div class="lightbox-stage" data-lb-stage>',
      '  <img class="lightbox-img" data-lb-img alt="">',
      '</div>',
      '<p class="lightbox-caption" data-lb-caption></p>'
    ].join("");

    document.body.appendChild(modal);

    var stage = modal.querySelector("[data-lb-stage]");
    var img = modal.querySelector("[data-lb-img]");
    var prevBtn = modal.querySelector("[data-lb-prev]");
    var nextBtn = modal.querySelector("[data-lb-next]");
    var zoomBtn = modal.querySelector("[data-lb-zoom]");
    var closeBtn = modal.querySelector("[data-lb-close]");

    function setZoom(zoomed) {
      lightboxState.zoomed = zoomed;
      stage.classList.toggle("is-zoomed", zoomed);
      zoomBtn.setAttribute("aria-pressed", String(zoomed));
      zoomBtn.textContent = zoomed ? "Fit screen" : "Zoom in";
      if (!zoomed) {
        stage.scrollTop = 0;
        stage.scrollLeft = 0;
      }
    }

    function renderCurrent() {
      var item = lightboxState.items[lightboxState.index];
      if (!item) return;

      var titleEl = modal.querySelector("#nutmeg-lightbox-title");
      var capEl = modal.querySelector("[data-lb-caption]");

      var prefix = lightboxState.items.length > 1
        ? "(" + (lightboxState.index + 1) + " / " + lightboxState.items.length + ") "
        : "";
      titleEl.textContent = prefix + (item.title || "Figure preview");
      img.src = item.src;
      img.alt = item.alt || item.title || "";
      capEl.textContent = item.caption || "";
      capEl.hidden = !item.caption;

      var multi = lightboxState.items.length > 1;
      prevBtn.hidden = !multi;
      nextBtn.hidden = !multi;
      setZoom(false);
    }

    function close() {
      modal.hidden = true;
      document.body.style.overflow = "";
      if (lightboxState.lastFocus && typeof lightboxState.lastFocus.focus === "function") {
        lightboxState.lastFocus.focus();
      }
    }

    prevBtn.addEventListener("click", function () {
      lightboxState.index = (lightboxState.index - 1 + lightboxState.items.length) % lightboxState.items.length;
      renderCurrent();
    });

    nextBtn.addEventListener("click", function () {
      lightboxState.index = (lightboxState.index + 1) % lightboxState.items.length;
      renderCurrent();
    });

    zoomBtn.addEventListener("click", function () {
      setZoom(!lightboxState.zoomed);
    });

    img.addEventListener("click", function () {
      setZoom(!lightboxState.zoomed);
    });

    closeBtn.addEventListener("click", close);

    modal.addEventListener("click", function (e) {
      if (e.target === modal) close();
    });

    document.addEventListener("keydown", function (e) {
      if (modal.hidden) return;
      if (e.key === "Escape") {
        e.preventDefault();
        close();
      } else if (e.key === "ArrowRight" && lightboxState.items.length > 1) {
        e.preventDefault();
        lightboxState.index = (lightboxState.index + 1) % lightboxState.items.length;
        renderCurrent();
      } else if (e.key === "ArrowLeft" && lightboxState.items.length > 1) {
        e.preventDefault();
        lightboxState.index = (lightboxState.index - 1 + lightboxState.items.length) % lightboxState.items.length;
        renderCurrent();
      } else if (e.key === "z" || e.key === "Z") {
        setZoom(!lightboxState.zoomed);
      }
    });

    lightboxState.el = modal;
    lightboxState.renderCurrent = renderCurrent;
    return modal;
  }

  function openLightbox(items, startIndex) {
    if (!items || !items.length) return;
    var modal = ensureLightbox();
    lightboxState.lastFocus = document.activeElement;
    lightboxState.items = items;
    lightboxState.index = Math.max(0, Math.min(startIndex || 0, items.length - 1));
    modal.hidden = false;
    document.body.style.overflow = "hidden";
    lightboxState.renderCurrent();
    var closeBtn = modal.querySelector("[data-lb-close]");
    if (closeBtn) closeBtn.focus();
  }

  function collectItemFromTrigger(trigger) {
    var src = trigger.getAttribute("data-lightbox-src") || trigger.getAttribute("src") || "";
    var title = trigger.getAttribute("data-lightbox-title") || trigger.getAttribute("alt") || "";
    var caption = trigger.getAttribute("data-lightbox-caption") || "";
    var alt = trigger.getAttribute("alt") || title;
    return { src: src, title: title, caption: caption, alt: alt };
  }

  function openLightboxFromTrigger(trigger) {
    var groupName = trigger.getAttribute("data-lightbox-group");
    if (groupName) {
      var groupNodes = Array.from(document.querySelectorAll('[data-lightbox-group="' + groupName + '"]'));
      /* Deduplicate by src in case both image and button carry the same group attribute */
      var items = [];
      var seen = {};
      var clickedSrc = trigger.getAttribute("data-lightbox-src") || trigger.getAttribute("src") || "";
      var startIdx = 0;

      groupNodes.forEach(function (node) {
        var item = collectItemFromTrigger(node);
        if (!item.src || seen[item.src]) return;
        seen[item.src] = true;
        if (item.src === clickedSrc) {
          startIdx = items.length;
        }
        items.push(item);
      });

      openLightbox(items, startIdx);
    } else {
      openLightbox([collectItemFromTrigger(trigger)], 0);
    }
  }

  function enhanceZoomableTriggers() {
    var zoomables = document.querySelectorAll("[data-zoomable]");
    zoomables.forEach(function (el) {
      var tag = el.tagName ? el.tagName.toUpperCase() : "";
      if (tag === "BUTTON" || tag === "A") return;
      if (!el.hasAttribute("tabindex")) {
        el.setAttribute("tabindex", "0");
      }
      if (!el.hasAttribute("role")) {
        el.setAttribute("role", "button");
      }
      if (!el.hasAttribute("aria-label")) {
        var label = el.getAttribute("data-lightbox-title") || el.getAttribute("alt") || "figure";
        el.setAttribute("aria-label", "Inspect " + label + " at full resolution");
      }
    });
  }

  function initLightboxTriggers() {
    enhanceZoomableTriggers();

    document.addEventListener("click", function (e) {
      var trigger = e.target.closest("[data-lightbox-src], [data-zoomable]");
      if (!trigger) return;
      openLightboxFromTrigger(trigger);
    });

    document.addEventListener("keydown", function (e) {
      if (e.key !== "Enter" && e.key !== " ") return;
      var trigger = e.target.closest("[data-zoomable]");
      if (!trigger) return;
      var tag = trigger.tagName ? trigger.tagName.toUpperCase() : "";
      if (tag === "BUTTON" || tag === "A") return;
      e.preventDefault();
      openLightboxFromTrigger(trigger);
    });
  }

  function initPanelToggles() {
    var groups = document.querySelectorAll("[data-panel-toggle-group]");
    groups.forEach(function (group) {
      var buttons = Array.from(group.querySelectorAll("button[aria-controls]"));
      if (!buttons.length) return;

      function activate(activeBtn) {
        buttons.forEach(function (btn) {
          var active = btn === activeBtn;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
          var panelId = btn.getAttribute("aria-controls");
          if (panelId) {
            var panel = document.getElementById(panelId);
            if (panel) panel.hidden = !active;
          }
        });
      }

      buttons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          activate(btn);
        });
      });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initStickyHeader();
    initMobileNav();
    initCopyButtons();
    initTabGroups();
    initPanelToggles();
    initLightboxTriggers();
  });

  window.NUTMEGCommon = {
    openLightbox: openLightbox,
    copyText: copyText,
    enhanceZoomableTriggers: enhanceZoomableTriggers
  };
})();
