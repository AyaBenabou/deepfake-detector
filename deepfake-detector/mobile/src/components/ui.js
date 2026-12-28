import React, { useEffect, useRef, useState } from "react";
import { AccessibilityInfo, ActivityIndicator, Animated, Easing, Pressable, StyleSheet, Text, View } from "react-native";

import { colors, gradients, radius, shadow, space, type } from "../theme";

function useReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    let active = true;
    AccessibilityInfo.isReduceMotionEnabled().then((value) => active && setReduced(value));
    const subscription = AccessibilityInfo.addEventListener("reduceMotionChanged", setReduced);
    return () => {
      active = false;
      subscription?.remove();
    };
  }, []);
  return reduced;
}

export function Card({ style, children }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

/** Fades its content in once, when it is mounted. */
export function Reveal({ children, style }) {
  const progress = useRef(new Animated.Value(0)).current;
  const reduced = useReducedMotion();
  useEffect(() => {
    if (reduced) {
      progress.setValue(1);
      return undefined;
    }
    const animation = Animated.timing(progress, {
      toValue: 1,
      duration: 320,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: true,
    });
    animation.start();
    return () => animation.stop();
  }, [progress, reduced]);
  const translateY = progress.interpolate({ inputRange: [0, 1], outputRange: [12, 0] });
  return <Animated.View style={[style, { opacity: progress, transform: [{ translateY }] }]}>{children}</Animated.View>;
}

export function Button({ title, onPress, disabled, loading, variant = "primary" }) {
  const primary = variant === "primary";
  const textColor = primary ? colors.onDark : variant === "danger" ? colors.ai : colors.accent;
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: !!(disabled || loading), busy: !!loading }}
      disabled={disabled || loading}
      onPress={onPress}
      style={({ pressed }) => [
        styles.button,
        primary ? styles.buttonPrimary : styles.buttonSecondary,
        disabled && !loading && styles.buttonDisabled,
        pressed && styles.pressed,
      ]}
    >
      {loading && <ActivityIndicator color={textColor} />}
      <Text style={[styles.buttonText, { color: textColor }]}>{title}</Text>
    </Pressable>
  );
}

export function Badge({ label, color = colors.accent, background = colors.accentSoft, style }) {
  return (
    <View style={[styles.badge, { backgroundColor: background }, style]}>
      <Text style={[styles.badgeText, { color }]}>{label}</Text>
    </View>
  );
}

export function ErrorBanner({ message, onRetry }) {
  if (!message) return null;
  return (
    <View style={styles.error} accessibilityRole="alert" accessibilityLiveRegion="polite">
      <Text style={styles.errorText}>{message}</Text>
      {onRetry && (
        <Pressable accessibilityRole="button" hitSlop={10} onPress={onRetry}>
          <Text style={styles.errorAction}>Réessayer</Text>
        </Pressable>
      )}
    </View>
  );
}

export function EmptyState({ title, body, children }) {
  return (
    <Card style={styles.empty}>
      <Text style={[type.title, styles.centered]}>{title}</Text>
      <Text style={[type.body, styles.centered]}>{body}</Text>
      {children}
    </Card>
  );
}

/** Placeholder shown while the server works. It carries no progress value on purpose. */
export function LoadingCard({ title, body }) {
  const pulse = useRef(new Animated.Value(1)).current;
  const reduced = useReducedMotion();
  useEffect(() => {
    if (reduced) return undefined;
    const step = (toValue) => Animated.timing(pulse, { toValue, duration: 700, useNativeDriver: true });
    const animation = Animated.loop(Animated.sequence([step(0.45), step(1)]));
    animation.start();
    return () => animation.stop();
  }, [pulse, reduced]);
  return (
    <Card>
      <Text style={type.heading}>{title}</Text>
      <Text style={type.small}>{body}</Text>
      <Animated.View style={{ opacity: pulse, gap: space.sm }}>
        {["100%", "86%", "94%", "58%"].map((width) => (
          <View key={width} style={[styles.skeleton, { width }]} />
        ))}
      </Animated.View>
    </Card>
  );
}

export function Segmented({ options, value, onChange }) {
  return (
    <View style={styles.segmented}>
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <Pressable
            key={option.value}
            accessibilityRole="button"
            accessibilityState={{ selected }}
            onPress={() => onChange(option.value)}
            style={[styles.segment, selected && styles.segmentSelected]}
          >
            <Text style={[styles.segmentText, selected && { color: colors.ink }]}>{option.label}</Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.surface, borderRadius: radius.lg, padding: space.xl, gap: space.md, ...shadow },
  button: {
    minHeight: 50,
    borderRadius: radius.md,
    paddingHorizontal: space.lg,
    paddingVertical: space.md,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: space.sm,
  },
  buttonPrimary: { backgroundColor: colors.accent, backgroundImage: gradients.button },
  buttonSecondary: { backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.line },
  buttonDisabled: { opacity: 0.45 },
  pressed: { opacity: 0.8 },
  buttonText: { fontSize: 15, fontWeight: "700", flexShrink: 1, textAlign: "center" },
  badge: { alignSelf: "flex-start", borderRadius: radius.sm, paddingHorizontal: 9, paddingVertical: 4 },
  badgeText: { fontSize: 12, fontWeight: "700" },
  error: { backgroundColor: colors.aiSoft, borderRadius: radius.md, padding: space.md, gap: space.sm },
  errorText: { fontSize: 14, lineHeight: 20, color: colors.ai },
  errorAction: { fontSize: 14, fontWeight: "700", color: colors.ai, textDecorationLine: "underline" },
  empty: { alignItems: "center", paddingVertical: space.xxl },
  centered: { textAlign: "center" },
  skeleton: { height: 12, borderRadius: 6, backgroundColor: colors.sunken },
  segmented: { flexDirection: "row", backgroundColor: colors.sunken, borderRadius: radius.md, padding: 4 },
  segment: { flex: 1, minHeight: 40, alignItems: "center", justifyContent: "center", borderRadius: 10 },
  segmentSelected: { backgroundColor: colors.surface },
  segmentText: { fontSize: 13, fontWeight: "600", color: colors.inkMuted },
});
