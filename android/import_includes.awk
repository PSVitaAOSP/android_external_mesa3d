# Android 8.1-9 (see mesa3d_cross.mk): turns a module's import_includes file
# ("-I dir -isystem dir ..." as build/make writes it) into meson list items
# with absolute paths: '-I/abs/dir', '-isystem/abs/dir',
# usage: awk -v top=$ANDROID_BUILD_TOP -f import_includes.awk FILE
{
   for (i = 1; i <= NF; i++) {
      f = $i
      if (f == "-I" || f == "-isystem") {
         p = f
         continue
      }
      if (p == "" && f ~ /^-isystem/) {
         p = "-isystem"
         f = substr(f, 9)
      } else if (p == "" && f ~ /^-I/) {
         p = "-I"
         f = substr(f, 3)
      }
      if (p == "")
         continue
      if (f !~ /^\//)
         f = top "/" f
      printf "%c%s%s%c, ", 39, p, f, 39
      p = ""
   }
}
