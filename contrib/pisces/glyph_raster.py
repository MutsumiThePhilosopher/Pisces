"""Render a bounded set of local glyphs into 8-bit alpha masks, without a display."""
from cffi import FFI
import numpy as np

ffi = FFI()
ffi.cdef("""
void *cairo_image_surface_create(int, int, int);
void *cairo_create(void *);
void *pango_cairo_create_layout(void *);
void *pango_font_description_from_string(const char *);
void pango_font_description_set_absolute_size(void *, double);
void pango_layout_set_font_description(void *, const void *);
void pango_font_description_free(void *);
void cairo_set_operator(void *, int);
void cairo_paint(void *);
void cairo_set_source_rgba(void *, double, double, double, double);
void cairo_move_to(void *, double, double);
void pango_layout_set_text(void *, const char *, int);
void pango_cairo_show_layout(void *, void *);
void cairo_surface_flush(void *);
unsigned char *cairo_image_surface_get_data(void *);
void g_object_unref(void *);
void cairo_destroy(void *);
void cairo_surface_destroy(void *);
""")
lib = ffi.dlopen("libpangocairo-1.0.so.0")
FAMILIES = ("Sans", "Sans Bold", "Serif", "Serif Bold")
ALPHA8, CLEAR, OVER = 2, 0, 2
SIDE = 32


def glyphs(name, px, chars):
    if name not in FAMILIES or not 6 <= px <= 22 or len(chars) > 21000:
        raise ValueError("unsupported render request")
    surface = lib.cairo_image_surface_create(ALPHA8, SIDE, SIDE)
    ctx = lib.cairo_create(surface)
    layout = lib.pango_cairo_create_layout(ctx)
    font = lib.pango_font_description_from_string(name.encode())
    try:
        lib.pango_font_description_set_absolute_size(font, round(px*1024))
        lib.pango_layout_set_font_description(layout, font)
        values = ffi.buffer(lib.cairo_image_surface_get_data(surface), SIDE*SIDE)
        out = np.empty((len(chars), SIDE, SIDE), np.uint8)
        for i, c in enumerate(chars):
            lib.cairo_set_operator(ctx, CLEAR)
            lib.cairo_paint(ctx)
            lib.cairo_set_operator(ctx, OVER)
            lib.cairo_set_source_rgba(ctx, 1, 1, 1, 1)
            lib.cairo_move_to(ctx, 2, 0)
            lib.pango_layout_set_text(layout, c.encode(), -1)
            lib.pango_cairo_show_layout(ctx, layout)
            lib.cairo_surface_flush(surface)
            out[i] = np.frombuffer(values, np.uint8).reshape(SIDE, SIDE)
        return out
    finally:
        lib.pango_font_description_free(font)
        lib.g_object_unref(layout)
        lib.cairo_destroy(ctx)
        lib.cairo_surface_destroy(surface)
