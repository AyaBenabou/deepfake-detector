import React, { useEffect, useRef, useState } from "react";
import { AccessibilityInfo, ActivityIndicator, Animated, Easing, Platform, Pressable, StyleSheet, Text, View } from "react-native";

import { Icon } from "./Icon";
import { colors, radius, shadow, space, type } from "../theme";

export function useReducedMotion() {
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

export function ModuleIntro({ label, title, body, icon, color = colors.accent, tint = colors.accentSoft }) {
  return (
    <View style={[styles.moduleIntro, { backgroundColor: tint, borderTopColor: color }]}>
      <View style={styles.moduleIntroLabelRow}>
        <View style={[styles.moduleIntroRule, { backgroundColor: color }]} />
        <Text style={styles.moduleIntroLabel}>{label}</Text>
      </View>
      <View style={styles.moduleIntroMain}>
        <View style={styles.moduleIntroCopy}>
          <Text style={styles.moduleIntroTitle}>{title}</Text>
          <Text style={type.body}>{body}</Text>
        </View>
        <View style={styles.moduleIntroIcon}>
          <Icon name={icon} color={color} size={24} />
        </View>
      </View>
    </View>
  );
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
      useNativeDriver: Platform.OS !== "web",
    });
    animation.start();
    return () => animation.stop();
  }, [progress, reduced]);
  const translateY = progress.interpolate({ inputRange: [0, 1], outputRange: [12, 0] });
  return <Animated.View style={[style, { opacity: progress, transform: [{ translateY }] }]}>{children}</Animated.View>;
}

export function Button({ title, onPress, disabled, loading, variant = "primary", icon }) {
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
      {loading ? <ActivityIndicator color={textColor} /> : icon ? <Icon name={icon} color={textColor} size={19} /> : null}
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
    const step = (toValue) => Animated.timing(pulse, { toValue, duration: 700, useNativeDriver: Platform.OS !== "web" });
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
  card: {
    backgroundColor: colors.surface,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: colors.line,
    padding: space.xl,
    gap: space.md,
    ...shadow,
  },
  moduleIntro: {
    padding: space.xl,
    gap: space.lg,
    borderWidth: 1,
    borderColor: colors.line,
    borderTopWidth: 3,
    borderRadius: 20,
    ...shadow,
  },
  moduleIntroLabelRow: { flexDirection: "row", alignItems: "center", gap: space.sm },
  moduleIntroRule: { width: 18, height: 2, borderRadius: 2 },
  moduleIntroLabel: { fontSize: 10, lineHeight: 14, fontWeight: "800", letterSpacing: 0.9, color: colors.inkMuted },
  moduleIntroMain: { flexDirection: "row", alignItems: "center", gap: space.md },
  moduleIntroCopy: { flex: 1, gap: space.xs },
  moduleIntroTitle: { fontSize: 27, lineHeight: 33, fontWeight: "700", letterSpacing: -0.5, color: colors.ink },
  moduleIntroIcon: {
    width: 56,
    height: 56,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 17,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
  },
  button: {
    minHeight: 54,
    borderRadius: 13,
    paddingHorizontal: space.lg,
    paddingVertical: 10,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: space.sm,
  },
  buttonPrimary: {
    backgroundColor: colors.accent,
  },
  buttonSecondary: { backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.line },
  buttonDisabled: { opacity: 0.45 },
  pressed: { opacity: 0.8 },
  buttonText: { fontSize: 15, fontWeight: "600", flexShrink: 1, textAlign: "center" },
  badge: { alignSelf: "flex-start", borderRadius: 11, paddingHorizontal: 10, paddingVertical: 5 },
  badgeText: { fontSize: 13, fontWeight: "700" },
  error: { backgroundColor: colors.aiSoft, borderRadius: radius.sm + 3, padding: space.md, gap: space.sm },
  errorText: { fontSize: 15, lineHeight: 22, color: colors.ai },
  errorAction: { fontSize: 15, fontWeight: "700", color: colors.ai, textDecorationLine: "underline" },
  empty: { alignItems: "center", paddingVertical: space.xxl },
  centered: { textAlign: "center" },
  skeleton: { height: 12, borderRadius: 6, backgroundColor: colors.sunken },
  segmented: { flexDirection: "row", backgroundColor: colors.sunken, borderRadius: radius.md, padding: 4 },
  segment: { flex: 1, minHeight: 40, alignItems: "center", justifyContent: "center", borderRadius: 10 },
  segmentSelected: { backgroundColor: colors.surface },
  segmentText: { fontSize: 14, fontWeight: "600", color: colors.inkMuted },
});
