setcpm(138/4)   // 138 beats a minute, 4 beats in a bar

// one chord per bar: Am, F, C, G
const chords = "<[a3,c4,e4] [f3,a3,c4] [g3,c4,e4] [g3,b3,d4]>"

const kick  = s("bd*4").gain(.9)
const clap  = s("~ cp ~ cp").gain(.5)
const hats  = s("[~ hh]*4").gain(.4)

// bass: silent on the kick, three quick notes after it
const bass  = note("<a1 f1 c2 g1>").struct("[~ x x x]*4")
  .s("sawtooth").lpf(500).decay(.1).sustain(0).gain(.6)

const pad   = note(chords).s("supersaw").lpf(1800).attack(.1).release(.3).gain(.25)

// the melody: numbers are steps of A minor, ~ is a rest, @ holds a note
const lead  = n("<[4 ~ 4 2 ~ 4 7@2] [5 ~ 5 4 ~ 2 0@2] [4 ~ 4 2 ~ 4 9@2] [8 ~ 7 6 ~ 4 6@2]>")
  .scale("A4:minor").s("supersaw").lpf(3500)
  .decay(.2).sustain(.4).delay(.4).room(.5).gain(.4)

// arrangement: how many bars, and what plays
arrange(
  [4, stack(kick, hats)],
  [4, stack(kick, hats, clap, bass)],
  [8, stack(pad, lead)],                          // breakdown
  [8, stack(kick, hats, clap, bass, pad, lead)]   // drop
)
