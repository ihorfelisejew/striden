/* STRIDEN: accessible, progressively enhanced storefront interactions. */
(() => {
  'use strict';
  const ready = () => {
    const $ = (selector, root = document) => root.querySelector(selector);
    const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const announcement = $('[data-announcement]');
    const announce = message => { if (announcement) announcement.textContent = message; };
    let toastTimer;
    const toast = (message, error = false) => {
      const element = $('[data-toast]');
      announce(message);
      if (!element) return;
      clearTimeout(toastTimer);
      element.textContent = message;
      element.hidden = false;
      element.classList.toggle('is-error', error);
      element.classList.add('is-visible');
      toastTimer = setTimeout(() => {
        element.classList.remove('is-visible');
        element.hidden = true;
      }, 4200);
    };

    // Overlays retain keyboard focus and always return it to their trigger.
    const overlayBindings = [];
    const bindOverlay = (triggerSelector, id, closeSelector) => {
      const panel = document.getElementById(id);
      const triggers = $$(triggerSelector);
      if (!panel || !triggers.length) return;
      let opener = triggers[0];
      const setOpen = open => {
        if (open) overlayBindings.forEach(item => { if (item.panel !== panel) item.close(false); });
        panel.hidden = !open;
        panel.classList.toggle('is-open', open);
        triggers.forEach(button => button.setAttribute('aria-expanded', String(open)));
        if (open) {
          const target = $('input,button,a[href],select,[tabindex="0"]', panel);
          if (target) target.focus();
        }
      };
      const close = (restore = true) => {
        if (panel.hidden) return;
        setOpen(false);
        if (restore && opener) opener.focus();
      };
      triggers.forEach(button => button.addEventListener('click', () => {
        opener = button;
        const open = panel.hidden;
        setOpen(open);
        if (!open) opener.focus();
      }));
      if (closeSelector) $$(closeSelector, panel).forEach(button => button.addEventListener('click', () => close()));
      panel.addEventListener('keydown', event => {
        if (event.key !== 'Tab') return;
        const items = $$('a[href],button:not([disabled]),input:not([disabled]),select,[tabindex="0"]', panel)
          .filter(element => !element.hidden && element.getClientRects().length);
        if (!items.length) return;
        const first = items[0], last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      });
      overlayBindings.push({panel, close});
    };
    bindOverlay('[data-menu-toggle]', 'mobile-menu', '[data-menu-close]');
    bindOverlay('[data-search-toggle]', 'search-panel', '[data-search-close]');
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape') overlayBindings.forEach(item => item.close());
    });
    document.addEventListener('click', event => {
      overlayBindings.forEach(item => {
        if (!item.panel.hidden && !item.panel.contains(event.target)
            && !event.target.closest('[data-menu-toggle],[data-search-toggle]')) item.close(false);
      });
    });

    // A native slider keeps the first slide usable even when JavaScript is off.
    const slides = $$('[data-hero-slide]');
    if (slides.length) {
      const hero = slides[0].closest('[data-hero],.hero') || slides[0].parentElement;
      const dots = $$('[data-hero-to]');
      let active = Math.max(0, slides.findIndex(slide => slide.classList.contains('is-active')));
      let timer, hovered = false, focused = false;
      const show = index => {
        active = (index + slides.length) % slides.length;
        slides.forEach((slide, i) => {
          slide.hidden = i !== active;
          slide.classList.toggle('is-active', i === active);
          slide.setAttribute('aria-hidden', String(i !== active));
        });
        dots.forEach((dot, i) => {
          const selected = i === active;
          dot.classList.toggle('is-active', selected);
          dot.setAttribute('aria-current', selected ? 'true' : 'false');
          dot.setAttribute('aria-pressed', String(selected));
        });
      };
      const schedule = () => {
        clearInterval(timer);
        if (slides.length > 1 && !motion.matches && !hovered && !focused && !document.hidden)
          timer = setInterval(() => show(active + 1), 6000);
      };
      dots.forEach((dot, i) => dot.addEventListener('click', () => {
        const requested = Number(dot.dataset.heroTo);
        show(Number.isInteger(requested) ? requested : i);
        schedule();
      }));
      $$('[data-hero-next]').forEach(button => button.addEventListener('click', () => { show(active + 1); schedule(); }));
      $$('[data-hero-prev]').forEach(button => button.addEventListener('click', () => { show(active - 1); schedule(); }));
      hero.addEventListener('mouseenter', () => { hovered = true; schedule(); });
      hero.addEventListener('mouseleave', () => { hovered = false; schedule(); });
      hero.addEventListener('focusin', () => { focused = true; schedule(); });
      hero.addEventListener('focusout', () => setTimeout(() => { focused = hero.contains(document.activeElement); schedule(); }, 0));
      document.addEventListener('visibilitychange', schedule);
      if (motion.addEventListener) motion.addEventListener('change', schedule);
      show(active); schedule();
    }

    $$('[data-qty-change]').forEach(button => button.addEventListener('click', () => {
      const wrapper = button.closest('[data-quantity]');
      const input = wrapper && $('input[name="quantity"]', wrapper);
      if (!input || input.disabled) return;
      const current = Number.parseInt(input.value, 10) || 1;
      const change = Number.parseInt(button.dataset.qtyChange, 10) || 0;
      input.value = String(Math.max(1, Math.min(20, current + change)));
      input.dispatchEvent(new Event('change', {bubbles: true}));
    }));
    $$('[data-gallery-thumb]').forEach(button => button.addEventListener('click', () => {
      const main = $('[data-gallery-main]');
      if (!main || !button.dataset.src) return;
      main.src = button.dataset.src;
      if (button.dataset.alt) main.alt = button.dataset.alt;
      $$('[data-gallery-thumb]').forEach(thumb => {
        const selected = thumb === button;
        thumb.setAttribute('aria-pressed', String(selected));
        thumb.classList.toggle('is-active', selected);
      });
    }));
    $$('[data-sort-select]').forEach(select => select.addEventListener('change', () => select.form.requestSubmit()));

    // Session and CSRF handling stay on Django. Never re-POST after a network
    // error: the original request may already have reached the server.
    if (window.fetch && window.FormData) $$('form[data-cart-add]').forEach(form => {
      form.addEventListener('submit', async event => {
        event.preventDefault();
        if (form.dataset.pending === 'true' || !form.reportValidity()) return;
        const button = event.submitter || $('[type="submit"]', form);
        const previous = button && button.innerHTML;
        form.dataset.pending = 'true';
        form.setAttribute('aria-busy', 'true');
        if (button) { button.disabled = true; button.textContent = 'Adding…'; }
        let added = false;
        try {
          const response = await fetch(form.action, {
            method: 'POST', body: new FormData(form), credentials: 'same-origin',
            headers: {'X-Requested-With': 'XMLHttpRequest', Accept: 'application/json'},
          });
          if (!response.headers.get('content-type')?.includes('application/json')) {
            if (response.redirected && response.ok) { location.assign(response.url); return; }
            throw new Error('Could not confirm your bag. Please refresh and check it before trying again.');
          }
          const data = await response.json();
          if (!response.ok || !data.ok) throw new Error(data.error || 'This item could not be added.');
          if (Number.isInteger(data.cart_count)) $$('[data-cart-count]').forEach(element => {
            element.textContent = String(data.cart_count);
            element.setAttribute('aria-label', `${data.cart_count} items in bag`);
          });
          added = true;
          if (button) button.textContent = 'Added to bag';
          toast(data.message || 'Added to your bag.');
        } catch (error) {
          toast(error.message || 'Could not confirm your bag. Check it before trying again.', true);
        } finally {
          form.dataset.pending = 'false'; form.removeAttribute('aria-busy');
          setTimeout(() => { if (button) { button.innerHTML = previous; button.disabled = false; } }, added ? 1200 : 0);
        }
      });
    });

    // Content is visible without JS; reduced-motion users never get reveals.
    const reveals = $$('[data-reveal]');
    if ('IntersectionObserver' in window && !motion.matches) {
      const observer = new IntersectionObserver(entries => entries.forEach(entry => {
        if (entry.isIntersecting) { entry.target.classList.add('is-visible'); observer.unobserve(entry.target); }
      }), {threshold: 0.08});
      reveals.forEach(element => observer.observe(element));
    } else reveals.forEach(element => element.classList.add('is-visible'));
    document.documentElement.classList.add('js');
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ready, {once: true});
  else ready();
})();

// Refresh only the analysis panel and job badges; preserve the review form.
(() => {
  const poll = async () => {
    const panel = document.querySelector('[data-analysis-url]');
    if (!panel || Number(panel.dataset.analysisPending) === 0) return;
    try {
      const response = await fetch(panel.dataset.analysisUrl, {cache: 'no-store', headers: {'Accept': 'application/json'}});
      if (!response.ok) throw new Error('Analysis status unavailable');
      const data = await response.json();
      data.reviews.forEach(review => {
        const badge = document.querySelector(`[data-review-status="${review.id}"]`);
        if (badge) {badge.textContent = review.label; badge.dataset.state = review.status;}
        const retry = document.querySelector(`[data-review-retry="${review.id}"]`);
        if (retry) retry.hidden = review.status !== 'failed';
      });
      if (panel.dataset.analysisVersion !== data.revision) {
        const openTopics = new Set([...panel.querySelectorAll('.aspect-evidence[open]')].map(d => d.closest('article').querySelector('h3').textContent));
        const template = document.createElement('template');
        template.innerHTML = data.html.trim();
        const replacement = template.content.firstElementChild;
        replacement.querySelectorAll('.aspect-evidence').forEach(d => {d.open = openTopics.has(d.closest('article').querySelector('h3').textContent);});
        const scroll = panel.scrollTop;
        panel.replaceWith(replacement);
        replacement.scrollTop = scroll;
      }
      if (data.pending > 0) window.setTimeout(poll, 2500);
    } catch (error) {window.setTimeout(poll, 5000);}
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', poll, {once:true});
  else poll();
})();
