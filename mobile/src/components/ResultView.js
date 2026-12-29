import React, { useMemo, useState } from "react";
import { Image, StyleSheet, Text, View } from "react-native";

import { colors, formatPercent, formatSigned, getVerdict, radius, space, type } from "../theme";
import { Badge, Card, Reveal, Segmented } from "./ui";

const DEFAULT_THRESHOLDS = { human: 0.4, ai: 0.6 };

function MediaResultPreview({ result }) {
  const heatmap = result.explanation?.heatmaps?.[0];
  if (heatmap?.image) {
    return (
      <View style={styles.resultPreview}>
        <Image
          source={{ uri: `data:image/jpeg;base64,${heatmap.image}` }}
          style={[styles.resultPreviewImage, { aspectRatio: heatmap.width / heatmap.height }]}
          resizeMode="contain"
          accessibilityLabel="Aperçu des zones analysées"
        />
      </View>
    );
  }

  return null;
}

/** Score placed on a scale that shows the thresholds used for the classification. */
function ScoreScale({ score, thresholds, lowLabel }) {
  const { human, ai } = thresholds;
  return (
    <View style={{ gap: space.sm }}>
      <View style={styles.scale}>
        <View style={[styles.zone, { flex: human, backgroundColor: colors.human }]} />
        <View style={[styles.zone, { flex: ai - human, backgroundColor: colors.uncertain }]} />
        <View style={[styles.zone, { flex: 1 - ai, backgroundColor: colors.ai }]} />
        <View style={[styles.marker, { left: `${score * 100}%` }]} />
      </View>
      <View style={styles.scaleLabels}>
        <Text style={type.small}>{lowLabel}</Text>
        <Text style={type.small}>Incertain</Text>
        <Text style={type.small}>IA</Text>
      </View>
    </View>
  );
}

function VerdictCard({ result }) {
  const verdict = getVerdict(result);
  const isText = result.media_type === "text";
  const confidence = Math.max(result.score, 1 - result.score);
  const displayedProbability = verdict.key === "human" ? 1 - result.score : result.score;
  const probabilityLabel = verdict.key === "human" ? "Probabilité d’authenticité" : "Probabilité IA";
  const notice =
    verdict.key === "human"
      ? "Aucune anomalie détectée"
      : verdict.key === "ai"
        ? "Des indices de génération artificielle ont été détectés"
        : "L’analyse ne permet pas de conclure avec certitude";
  const lowLabel = isText ? "Humain" : "Réel";
  return (
    <Card>
      <View style={[styles.resultSymbol, { borderColor: verdict.color }]}>
        <Text style={[styles.resultSymbolText, { color: verdict.color }]}>
          {verdict.key === "human" ? "✓" : verdict.key === "ai" ? "!" : "?"}
        </Text>
      </View>
      <Badge label={`Classe : ${verdict.short}`} color={verdict.color} background={verdict.soft} style={styles.resultBadge} />
      <Text style={[type.display, styles.resultTitle, { color: verdict.color }]}>{verdict.title}</Text>
      {verdict.key === "human" && (
        <Text style={styles.resultProbability}>
          {probabilityLabel} : {formatPercent(displayedProbability, 1)}
        </Text>
      )}
      <View style={styles.resultDivider} />
      {!isText && <MediaResultPreview result={result} />}
      {!isText && (
        <View style={[styles.anomalyNotice, { backgroundColor: verdict.soft }]}>
          <View style={[styles.noticeIcon, { backgroundColor: verdict.color }]}>
            <Text style={styles.noticeIconText}>
              {verdict.key === "human" ? "✓" : verdict.key === "ai" ? "!" : "?"}
            </Text>
          </View>
          <Text style={styles.noticeText}>{notice}</Text>
        </View>
      )}
      <View style={styles.figures}>
        <View style={styles.figure}>
          <Text style={styles.bigNumber}>{formatPercent(result.score, 1)}</Text>
          <Text style={type.small}>Probabilité IA</Text>
        </View>
        <View style={styles.figure}>
          <Text style={styles.bigNumber}>{formatPercent(confidence, 1)}</Text>
          <Text style={type.small}>Confiance ({result.score >= 0.5 ? "IA" : lowLabel.toLowerCase()})</Text>
        </View>
      </View>
      <ScoreScale score={result.score} thresholds={result.thresholds || DEFAULT_THRESHOLDS} lowLabel={lowLabel} />
      <Text style={type.small}>
        Le score mesure la certitude du modèle, pas la raison de son choix. C’est une estimation, pas une preuve.
        {isText &&
          " Le modèle a appris sur des réponses de ChatGPT de 2022 : sur d’autres textes, il se trompe plus souvent que ce score ne le laisse penser."}
      </Text>
    </Card>
  );
}

/** Horizontal bar growing left (human) or right (AI) from a central axis. */
function ContributionRow({ label, detail, value, max }) {
  const width = `${max > 0 ? Math.min(100, (Math.abs(value) / max) * 100) : 0}%`;
  const isAi = value > 0;
  return (
    <View style={{ gap: 6 }}>
      <View style={styles.rowBetween}>
        <Text style={[type.body, styles.rowLabel]}>
          {label}
          {detail ? <Text style={type.small}> {detail}</Text> : null}
        </Text>
        <Text style={[type.figure, { color: isAi ? colors.ai : colors.human }]}>{formatSigned(value)}</Text>
      </View>
      <View style={styles.diverging}>
        <View style={[styles.half, { alignItems: "flex-end" }]}>
          {!isAi && <View style={[styles.fill, { width, backgroundColor: colors.human }]} />}
        </View>
        <View style={styles.axis} />
        <View style={styles.half}>
          {isAi && <View style={[styles.fill, { width, backgroundColor: colors.ai }]} />}
        </View>
      </View>
    </View>
  );
}

function Legend() {
  return (
    <View style={styles.legend}>
      <Text style={[styles.legendItem, highlight(-2)]}> vers l’humain </Text>
      <Text style={[styles.legendItem, highlight(2)]}> vers l’IA </Text>
      <Text style={type.small}>teinte plus forte = poids plus élevé</Text>
    </View>
  );
}

function highlight(level) {
  if (level === 2) return { backgroundColor: "#F3B6A6", color: "#6B1D0C", textDecorationLine: "underline" };
  if (level === 1) return { backgroundColor: colors.aiSoft, color: colors.ink };
  if (level === -1) return { backgroundColor: colors.humanSoft, color: colors.ink };
  if (level === -2) return { backgroundColor: "#AFD3E4", color: "#0B3B52" };
  return null;
}

/** Bucket contributions and merge neighbours, to keep the number of text nodes low. */
function toRuns(items) {
  const max = Math.max(...items.map((item) => Math.abs(item.contribution)), 0);
  const runs = [];
  for (const { text, contribution } of items) {
    const strength = max > 0 ? Math.abs(contribution) / max : 0;
    const level = (strength > 0.5 ? 2 : strength > 0.18 ? 1 : 0) * Math.sign(contribution);
    const last = runs[runs.length - 1];
    if (last && last.level === level) last.text += ` ${text}`;
    else runs.push({ text, level });
  }
  return runs;
}

function HighlightedText({ explanation }) {
  const [unit, setUnit] = useState("tokens");
  const runs = useMemo(() => toRuns(explanation[unit]), [explanation, unit]);
  return (
    <Card>
      <Text style={type.title}>Passages déterminants</Text>
      <Segmented
        value={unit}
        onChange={setUnit}
        options={[
          { value: "tokens", label: "Par mot" },
          { value: "sentences", label: "Par phrase" },
        ]}
      />
      <Legend />
      <Text style={styles.analysed} selectable>
        {runs.map((run, index) => (
          <React.Fragment key={index}>
            {index > 0 ? " " : ""}
            <Text style={highlight(run.level)}>{run.text}</Text>
          </React.Fragment>
        ))}
      </Text>
      <Text style={type.small}>Texte tel que lu par le modèle : espaces normalisés, liens remplacés par « URL ».</Text>
    </Card>
  );
}

function TextExplanation({ result }) {
  const { explanation } = result;
  const { ai, human } = explanation.top_terms;
  const terms = [...ai.slice(0, 5), ...human.slice(0, 5)];
  const maxTerm = Math.max(...terms.map((t) => Math.abs(t.contribution)), 0);
  const balance = [
    { label: "Indices vers l’IA", value: explanation.ai_push },
    { label: "Indices vers l’humain", value: explanation.human_push },
    { label: "Point de départ du modèle", value: explanation.intercept },
  ];
  const maxBalance = Math.max(...balance.map((b) => Math.abs(b.value)));
  return (
    <>
      <Card>
        <Text style={type.title}>Pourquoi ce résultat</Text>
        <Text style={type.body}>{result.explication}</Text>
        {balance.map((item) => (
          <ContributionRow key={item.label} {...item} max={maxBalance} />
        ))}
        <View style={[styles.rowBetween, styles.total]}>
          <Text style={type.heading}>Total</Text>
          <Text style={type.figure}>
            {formatSigned(explanation.logit)} → {formatPercent(result.score, 1)}
          </Text>
        </View>
        <Text style={type.small}>
          Au-dessus de zéro, le total penche vers l’IA. Ces poids sont ceux du calcul du modèle, pas une
          interprétation ajoutée après coup.
        </Text>
      </Card>

      <HighlightedText explanation={explanation} />

      <Card>
        <Text style={type.title}>Indicateurs clés</Text>
        {terms.length > 0 ? (
          terms.map((item) => (
            <ContributionRow
              key={item.term}
              label={`«\u00a0${item.term}\u00a0»`}
              detail={item.count > 1 ? `× ${item.count}` : ""}
              value={item.contribution}
              max={maxTerm}
            />
          ))
        ) : (
          <Text style={type.body}>Aucun mot de ce texte n’est connu du modèle.</Text>
        )}
        <View style={styles.divider} />
        <Text style={type.heading}>D’où vient le poids</Text>
        <View style={styles.rowBetween}>
          <Text style={type.body}>Mots et expressions</Text>
          <Text style={type.figure}>{formatSigned(explanation.families.words)}</Text>
        </View>
        <View style={styles.rowBetween}>
          <Text style={[type.body, styles.rowLabel]}>Suites de lettres et ponctuation</Text>
          <Text style={type.figure}>{formatSigned(explanation.families.characters)}</Text>
        </View>
      </Card>
    </>
  );
}

function ScoreRow({ label, score }) {
  const color = getVerdict({
    label: score >= 0.6 ? "probablement généré" : score <= 0.4 ? "probablement réel" : "incertain",
  }).color;
  return (
    <View style={styles.scoreRow}>
      <Text style={styles.scoreLabel}>{label}</Text>
      <View style={styles.track}>
        <View style={[styles.fill, { width: `${score * 100}%`, backgroundColor: color }]} />
      </View>
      <Text style={[type.figure, styles.scoreValue]}>{formatPercent(score)}</Text>
    </View>
  );
}

const seconds = (value) => `${value.toFixed(1).replace(".", ",")} s`;

const METHOD_NOTES = {
  image:
    "Méthode : occlusion. Chaque zone est masquée, puis le modèle est relancé. Une zone est colorée selon ce que son absence change.",
  video:
    "Méthode : occlusion. Le modèle ne lit que le visage recadré. Chaque zone est masquée, puis le modèle est relancé sur l’image la plus marquante.",
  audio:
    "Méthode : occlusion. Chaque demi-seconde est masquée, puis le modèle est relancé. Graves en bas, aigus en haut.",
};

const HEATMAP_TITLES = {
  image: "Zones qui ont compté",
  video: "Zones du visage qui ont compté",
  audio: "Moments qui ont compté",
};

function Heatmap({ item, label }) {
  return (
    <View style={styles.heatmap}>
      <Image
        source={{ uri: `data:image/jpeg;base64,${item.image}` }}
        style={[styles.heatmapImage, { aspectRatio: item.width / item.height }]}
        resizeMode="contain"
        accessibilityLabel={label}
      />
      {item.t != null && (
        <Text style={type.small}>
          À {seconds(item.t)} · IA {formatPercent(item.score)}
        </Text>
      )}
    </View>
  );
}

const PARTS = {
  image: { name: "zones", scope: "de l’image" },
  video: { name: "zones", scope: "du visage ci-dessus" },
  audio: { name: "moments", scope: "de cette fenêtre" },
};

/** Counter-test: the server ran the model again without the parts supporting the result. */
function CounterTest({ check, mediaType }) {
  const { name, scope } = PARTS[mediaType];
  const side = check.towards === "ai" ? "l’IA" : "le réel";
  if (!check.masked_share) {
    return <Text style={type.body}>Aucune partie isolée ne pousse vers {side} : le résultat vient de l’ensemble.</Text>;
  }
  const change = check.score_after - check.score_before;
  const confirmed = check.towards === "ai" ? change < -0.05 : change > 0.05;
  return (
    <View style={styles.check}>
      <Text style={type.heading}>Contre-épreuve</Text>
      <Text style={type.body}>
        Sans les {name} qui poussent le plus vers {side} ({formatPercent(check.masked_share)} {scope}), la probabilité IA
        passe de {formatPercent(check.score_before)} à {formatPercent(check.score_after)}.
      </Text>
      <Text style={type.small}>
        {confirmed
          ? `Le modèle s’appuyait bien sur ces ${name}.`
          : `L’écart est faible : le résultat ne repose pas sur ces seuls ${name}.`}
      </Text>
    </View>
  );
}

function HeatmapCard({ result }) {
  const { heatmaps, check, window } = result.explanation;
  const [first, ...others] = heatmaps;
  const mediaType = result.media_type;
  const label = `${HEATMAP_TITLES[mediaType]} : rouge vers l’IA, bleu vers le réel`;
  return (
    <Card>
      <Text style={type.title}>{HEATMAP_TITLES[mediaType]}</Text>
      {window && (
        <Text style={type.body}>
          Fenêtre la plus influente : {seconds(window.t_debut)} – {seconds(window.t_fin)}
        </Text>
      )}
      <View style={styles.legend}>
        <View style={[styles.swatch, { backgroundColor: "rgb(214, 40, 20)" }]} />
        <Text style={type.small}>vers l’IA</Text>
        <View style={[styles.swatch, { backgroundColor: "rgb(20, 110, 190)" }]} />
        <Text style={type.small}>vers le réel</Text>
        <Text style={type.small}>teinte forte = effet élevé</Text>
      </View>
      <Heatmap item={first} label={label} />
      {others.length > 0 && (
        <View style={styles.heatmapRow}>
          {others.map((item) => (
            <Heatmap key={item.t} item={item} label={label} />
          ))}
        </View>
      )}
      <CounterTest check={check} mediaType={mediaType} />
      <Text style={type.small}>{METHOD_NOTES[mediaType]}</Text>
    </Card>
  );
}

const hertz = (value) => (value >= 1000 ? `${(value / 1000).toFixed(1).replace(".", ",")} kHz` : `${value} Hz`);

function AudioInfluence({ explanation }) {
  const { times, bands } = explanation;
  const max = Math.max(...[...times, ...bands].map((item) => Math.abs(item.contribution)));
  return (
    <Card>
      <Text style={type.title}>Influence dans le son</Text>
      <Text style={type.small}>
        Effet sur le modèle quand cette partie est masquée. À droite : vers l’IA. À gauche : vers le réel.
      </Text>
      <Text style={type.heading}>Par moment</Text>
      {times.map((item) => (
        <ContributionRow
          key={item.t_debut}
          label={`${seconds(item.t_debut)} – ${seconds(item.t_fin)}`}
          detail={item.padding ? "silence ajouté" : ""}
          value={item.contribution}
          max={max}
        />
      ))}
      <View style={styles.divider} />
      <Text style={type.heading}>Par hauteur de son</Text>
      {bands.map((item) => (
        <ContributionRow
          key={item.hz_min}
          label={`${hertz(item.hz_min)} – ${hertz(item.hz_max)}`}
          value={item.contribution}
          max={max}
        />
      ))}
    </Card>
  );
}

function MediaExplanation({ result }) {
  const segments = result.segments || [];
  const frames = result.frames || [];
  const models = Object.entries(result.models || {});
  // Analyses saved before heatmaps existed have no explanation.
  const { explanation } = result;
  return (
    <>
      {explanation && <HeatmapCard result={result} />}
      {explanation?.times && <AudioInfluence explanation={explanation} />}
      <Card>
        <Text style={type.title}>Mesures</Text>
        <Text style={type.body}>{result.explication}</Text>
        {result.media_type === "video" && (
          <Text style={type.small}>
            Le modèle cherche les visages échangés ou retouchés. Il n’est pas fait pour les vidéos entièrement créées par
            IA (Sora, Veo…) : un score bas ne les exclut pas.
          </Text>
        )}
        <Text style={type.small}>
          Ces couleurs montrent où regarde le modèle, pas ce qu’il y a reconnu. Une zone rouge n’est pas la preuve d’une
          retouche à cet endroit.
        </Text>
      </Card>
      {segments.length > 0 && (
        <Card>
          <Text style={type.title}>Score par fenêtre de 4 s</Text>
          {segments.map((s) => (
            <ScoreRow key={s.t_debut} label={`${seconds(s.t_debut)} – ${seconds(s.t_fin)}`} score={s.score} />
          ))}
        </Card>
      )}
      {frames.length > 0 && (
        <Card>
          <Text style={type.title}>Score par image analysée</Text>
          {frames.map((f, index) => (
            <ScoreRow key={index} label={seconds(f.t)} score={f.score} />
          ))}
        </Card>
      )}
      {models.length > 1 && (
        <Card>
          <Text style={type.title}>Avis de chaque modèle</Text>
          {models.map(([name, score]) => (
            <ScoreRow key={name} label={name} score={score} />
          ))}
        </Card>
      )}
    </>
  );
}

function Details({ result }) {
  const rows = [
    ["Mode d’exécution", result.execution === "local" ? "Local (Edge · hors-ligne)" : "Serveur (API)"],
    ["Modèle", Object.keys(result.models || {}).join(", ")],
    ["Mots analysés", result.word_count],
    ["Durée du média", result.duration_seconds != null ? seconds(result.duration_seconds) : null],
    ["Temps de calcul", result.elapsed_seconds != null ? `${String(result.elapsed_seconds).replace(".", ",")} s` : null],
  ].filter(([, value]) => value != null && value !== "");
  return (
    <Card>
      <Text style={type.heading}>Détails de l’analyse</Text>
      {rows.map(([label, value]) => (
        <View key={label} style={styles.rowBetween}>
          <Text style={type.small}>{label}</Text>
          <Text style={[type.small, styles.detailValue]}>{value}</Text>
        </View>
      ))}
    </Card>
  );
}

export function ResultView({ result }) {
  return (
    <Reveal style={{ gap: space.lg }}>
      <VerdictCard result={result} />
      {result.media_type === "text" ? <TextExplanation result={result} /> : <MediaExplanation result={result} />}
      <Details result={result} />
    </Reveal>
  );
}

const styles = StyleSheet.create({
  heatmap: { flex: 1, gap: space.xs },
  heatmapImage: { width: "100%", borderRadius: radius.sm, backgroundColor: colors.sunken },
  heatmapRow: { flexDirection: "row", gap: space.md },
  swatch: { width: 14, height: 14, borderRadius: 4 },
  check: { backgroundColor: colors.canvas, borderRadius: radius.md, padding: space.md, gap: space.xs },
  resultBadge: { alignSelf: "center" },
  resultTitle: { fontSize: 24, lineHeight: 31, textAlign: "center" },
  resultSymbol: {
    width: 96,
    height: 96,
    borderRadius: 48,
    borderWidth: 6,
    alignSelf: "center",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: space.xs,
  },
  resultSymbolText: { fontSize: 50, lineHeight: 58, fontWeight: "500" },
  resultProbability: { color: colors.inkSoft, fontSize: 14, textAlign: "center" },
  resultDivider: { height: 1, backgroundColor: colors.line, marginVertical: space.xs },
  resultPreview: { maxHeight: 156, overflow: "hidden", borderRadius: 12, backgroundColor: colors.sunken },
  resultPreviewImage: { width: "100%", maxHeight: 156, backgroundColor: colors.sunken },
  anomalyNotice: {
    minHeight: 52,
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 10,
    flexDirection: "row",
    alignItems: "center",
    marginBottom: space.sm,
  },
  noticeIcon: {
    width: 25,
    height: 25,
    borderRadius: 13,
    alignItems: "center",
    justifyContent: "center",
    marginRight: 11,
  },
  noticeIconText: { color: colors.onDark, fontSize: 14, fontWeight: "700" },
  noticeText: { flex: 1, color: colors.ink, fontSize: 14, lineHeight: 20 },
  figures: { flexDirection: "row", gap: space.md },
  figure: {
    flex: 1,
    gap: space.xs,
    padding: space.md,
    borderRadius: 13,
    backgroundColor: colors.sunken,
  },
  bigNumber: { fontSize: 24, fontWeight: "700", fontVariant: ["tabular-nums"], color: colors.ink },
  scale: { flexDirection: "row", gap: 2, height: 10, marginTop: space.xs },
  zone: { height: 10, borderRadius: 3 },
  marker: {
    position: "absolute",
    top: -5,
    width: 6,
    height: 20,
    marginLeft: -3,
    borderRadius: 3,
    backgroundColor: colors.ink,
    borderWidth: 1,
    borderColor: colors.surface,
  },
  scaleLabels: { flexDirection: "row", justifyContent: "space-between" },
  rowBetween: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: space.md },
  rowLabel: { flex: 1 },
  diverging: { flexDirection: "row", alignItems: "center", height: 8 },
  half: { flex: 1, height: 8, backgroundColor: colors.sunken },
  axis: { width: 2, height: 14, backgroundColor: colors.inkMuted },
  fill: { height: 8, borderRadius: 2 },
  legend: { flexDirection: "row", flexWrap: "wrap", alignItems: "center", gap: space.sm },
  legendItem: { fontSize: 14, lineHeight: 21 },
  analysed: { fontSize: 16, lineHeight: 27, color: colors.inkSoft },
  total: { borderTopWidth: 1, borderTopColor: colors.line, paddingTop: space.md },
  divider: { height: 1, backgroundColor: colors.line },
  scoreRow: { flexDirection: "row", alignItems: "center", gap: space.sm },
  scoreLabel: { width: 112, fontSize: 14, color: colors.inkSoft },
  scoreValue: { width: 48, textAlign: "right" },
  track: { flex: 1, height: 8, borderRadius: 2, backgroundColor: colors.sunken, overflow: "hidden" },
  detailValue: { flex: 1, textAlign: "right", color: colors.ink },
});
