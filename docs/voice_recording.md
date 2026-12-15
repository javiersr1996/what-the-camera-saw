# Guion para grabar la voz

1. Graba una nota de voz con el móvil en una habitación silenciosa, con el teléfono a unos 20 cm de la boca.
2. Lee las 26 frases de abajo seguidas, en orden y a ritmo normal, con una pausa breve entre frases. A ritmo normal salen unos 2 minutos y medio; la grabación no puede pasar de 2 minutos y 55 segundos. Si te trabas en una frase, repítela entera y sigue: el corte lo hace Claude.
3. Los números están escritos en letras, tal como se dicen en inglés: lee exactamente lo que pone, nada más.
4. Sube el archivo (m4a, mp3, wav, ogg u opus) a Google Drive con un nombre que empiece por `voz-ac2`; el montaje (`scripts/make_video.py --voice`) lo hace Claude.

## If you keep only what the camera saw, your block length describes the camera, not your team.

## Broadcast tracking comes from the TV picture, and the camera follows the ball.

## At this reception SkillCorner filled in seven of these eleven defenders; the camera saw four.

## In twenty matches the camera saw about half the positions; the rest is filled in.

## Defending happens away from the ball, where the camera sees least.

## So for the Cup's theme, defensive positioning, I asked: how much of a defensive metric is the camera?

## I built a reliability tag for seven defensive metrics, from pressure on the receiver to block length.

## It says how much a metric changes when you keep only the moments seen whole.

## Two things can go wrong. First, the fill-in can put a hidden player in the wrong place.

## So I ran a fill check: hide players the camera did see, fill them back in, measure the error:

## about one metre on line depth, at most six on block length.

## Second, the selection: whole lines and blocks are seen mostly near the ball.

## The code computes each metric twice, on all moments and on those seen whole.

## Seen whole, the back four sit seven to fourteen metres deeper than on all moments,

## the block is seventeen to thirty-seven metres shorter, in all twenty matches.

## Part of that is where the ball was. With the ball zone and set plays matched, the line's shift reverses and falls under two metres.

## The block's shift shrinks but stays: two to nine metres shorter, beyond the fill check's error in eight of ten working matches.

## Pressure and nearest rival move less than the fill check's error. By my pre-registered definition, both hold up.

## To compare teams, line depth mostly keeps its order; block length, seen whole, reorders them.

## I also asked one question, with a kill rule written first: does pressure reduce the ball's advance?

## My own rule killed it: the ball's advance already differed before the reception.

## What this means for an analyst: keep the fill-in, don't filter it out,

## and report each metric with its tag.

## It is all open source under MIT, and a script checks the numbers you just heard.

## A metric is just a function: plug in your own and get its tag.

## Clone it, run one match, tag your metrics.
