import React from "react";
import { View } from "react-native";

/** Small icon set drawn with views, so that no icon font has to be bundled. */
export function Icon({ name, color, size = 22 }) {
  const u = size / 22;
  const line = (style, key) => (
    <View key={key} style={[{ backgroundColor: color, borderRadius: 2 * u }, style]} />
  );
  const box = { width: size, height: size, alignItems: "center", justifyContent: "center" };

  if (name === "home") {
    const cell = { width: 7.5 * u, height: 7.5 * u };
    return (
      <View style={[box, { flexDirection: "row", flexWrap: "wrap", gap: 3 * u, padding: 2 * u }]}>
        {[0, 1, 2, 3].map((i) => line(cell, i))}
      </View>
    );
  }
  if (name === "text") {
    return (
      <View style={[box, { alignItems: "flex-start", gap: 3 * u, paddingLeft: 2 * u }]}>
        {[18, 14, 18, 9].map((width, i) => line({ width: width * u, height: 2.2 * u }, i))}
      </View>
    );
  }
  if (name === "media" || name === "audio") {
    return (
      <View style={[box, { flexDirection: "row", gap: 2.2 * u }]}>
        {[7, 14, 19, 11, 6].map((height, i) => line({ width: 2.2 * u, height: height * u }, i))}
      </View>
    );
  }
  if (name === "image") {
    return (
      <View style={box}>
        <View
          style={{
            width: 19 * u,
            height: 16 * u,
            borderWidth: 1.8 * u,
            borderColor: color,
            borderRadius: 3 * u,
            overflow: "hidden",
          }}
        >
          <View
            style={{
              position: "absolute",
              top: 2 * u,
              right: 3 * u,
              width: 3 * u,
              height: 3 * u,
              borderRadius: 2 * u,
              backgroundColor: color,
            }}
          />
          <View
            style={{
              position: "absolute",
              bottom: -4 * u,
              left: 1 * u,
              width: 10 * u,
              height: 10 * u,
              borderWidth: 1.6 * u,
              borderColor: color,
              transform: [{ rotate: "45deg" }],
            }}
          />
          <View
            style={{
              position: "absolute",
              bottom: -6 * u,
              right: 0,
              width: 12 * u,
              height: 12 * u,
              borderWidth: 1.6 * u,
              borderColor: color,
              transform: [{ rotate: "45deg" }],
            }}
          />
        </View>
      </View>
    );
  }
  if (name === "video") {
    return (
      <View style={box}>
        <View
          style={{
            width: 19 * u,
            height: 15 * u,
            borderWidth: 1.8 * u,
            borderColor: color,
            borderRadius: 3 * u,
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <View
            style={{
              width: 0,
              height: 0,
              marginLeft: 2 * u,
              borderTopWidth: 4.5 * u,
              borderBottomWidth: 4.5 * u,
              borderLeftWidth: 7 * u,
              borderTopColor: "transparent",
              borderBottomColor: "transparent",
              borderLeftColor: color,
            }}
          />
        </View>
      </View>
    );
  }
  if (name === "history") {
    return (
      <View style={box}>
        <View
          style={{
            width: 19 * u,
            height: 19 * u,
            borderRadius: 10 * u,
            borderWidth: 2 * u,
            borderColor: color,
          }}
        />
        {line({ position: "absolute", left: 10 * u, top: 5.5 * u, width: 2 * u, height: 6.5 * u })}
        {line({ position: "absolute", left: 10 * u, top: 10 * u, width: 6 * u, height: 2 * u })}
      </View>
    );
  }
  if (name === "settings") {
    return (
      <View style={[box, { gap: 5 * u }]}>
        {[4, 11].map((left, i) => (
          <View key={i} style={{ width: 19 * u, height: 6 * u, justifyContent: "center" }}>
            {line({ height: 2 * u })}
            {line({ position: "absolute", left: left * u, width: 5 * u, height: 6 * u })}
          </View>
        ))}
      </View>
    );
  }
  if (name === "folder") {
    return (
      <View style={[box, { alignItems: "flex-start", justifyContent: "center" }]}>
        <View
          style={{
            position: "absolute",
            top: 4 * u,
            left: 2 * u,
            width: 9 * u,
            height: 5 * u,
            borderTopLeftRadius: 3 * u,
            borderTopRightRadius: 3 * u,
            backgroundColor: color,
          }}
        />
        <View
          style={{
            position: "absolute",
            bottom: 3 * u,
            left: 2 * u,
            width: 18 * u,
            height: 13 * u,
            borderRadius: 3 * u,
            backgroundColor: color,
          }}
        />
      </View>
    );
  }
  if (name === "search") {
    return (
      <View style={box}>
        <View
          style={{
            position: "absolute",
            top: 2 * u,
            left: 2 * u,
            width: 14 * u,
            height: 14 * u,
            borderRadius: 8 * u,
            borderWidth: 2.5 * u,
            borderColor: color,
          }}
        />
        {line({ position: "absolute", right: 1 * u, bottom: 2 * u, width: 8 * u, height: 2.5 * u, transform: [{ rotate: "45deg" }] })}
      </View>
    );
  }
  const rotation = { back: "45deg", forward: "225deg" }[name];
  return (
    <View style={box}>
      <View
        style={{
          width: 10 * u,
          height: 10 * u,
          borderLeftWidth: 2.2 * u,
          borderBottomWidth: 2.2 * u,
          borderColor: color,
          transform: [{ rotate: rotation }],
        }}
      />
    </View>
  );
}
