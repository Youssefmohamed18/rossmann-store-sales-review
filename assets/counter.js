window.dash_clientside = Object.assign({}, window.dash_clientside, {
    kpi: {
        animate: function (values) {
            if (!Array.isArray(values) || values.length !== 4) {
                return Array(4).fill(window.dash_clientside.no_update);
            }

            if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
                requestAnimationFrame(() => {
                    for (const id of ["kpi-rows", "kpi-stores", "kpi-mean-sales", "kpi-promo-share"]) {
                        const label = document.getElementById(id);
                        if (label && label.animate) {
                            label.animate([{ opacity: 0.55 }, { opacity: 1 }], { duration: 240 });
                        }
                    }
                });
            }

            return values;
        },
    },
});
